import copy
from pathlib import Path
import torch
import torch.optim as optim
from torch.nn import functional as F
import numpy as np
from models.fm import MappingNet
import utils.utils as utils

class Trainer:
    def __init__(self, args):
        self.args = args
        self.graphs = {}
        self.alternatives = {}
        if args.graph_eval and (not args.diagnose or args.neighbor_mode != 'fuse' or args.topk != 1):
            raise ValueError("Graph suite requires --diagnose with top-1 fusion")
        if args.diagnose:
            if not args.val_classes or args.setting != 'ZSL' or not args.use_features:
                raise ValueError("Diagnostics require proxy ZSL with precomputed features")
            if args.total_iter % args.eval_iter or args.total_iter - 5 * args.eval_iter <= args.align_iter:
                raise ValueError("Diagnostics require six phase-2 evaluations ending at total_iter")
            self.diagnostic_errors = []
        ##### ---- Logger ---- #####
        self.logger = utils.get_logger(self.args.out_dir)
        self.logger.info(f'Training Flora on {args.task_name} dataset.')
        ##### ---- Task ---- #####
        self.logger.info(f"seed={args.seed} CDA={args.cda} lambda_align={args.lambda_align} lambda_cfm={args.lambda_cfm}")
        self.load_task()
        ##### ---- Load Data ---- #####
        self.load_data()
        ##### ---- Initialize MappingNet and Optimizer---- #####
        self.load_mapping_model()
        ##### ---- Initialize Seen Semantics & Skeleton Features ---- #####
        self.load_prototypes()
        ##### ---- Initialize Best Accuracy ---- #####
        self.best_accuracy = [float('-inf')]*4  # [ZSL GZSL-Seen GZSL-Unseen GZSL-H]

    
    def load_task(self):
        # load train and test data
        self.num_classes, self.unseen_classes, self.seen_classes, self.train_label_dict, self.test_zsl_label_dict, self.test_gzsl_label_dict = utils.task_definition(self.args.task_name)
        self.logger.info(f'Loading task done.')
    
    def load_data(self):
        Feeder = utils.import_class(self.args.feeder)
        self.data_loader = dict()
        self.data_loader['train'] = utils.load_data(Feeder, self.args, self.unseen_classes, utils.init_seed, self.args.train_batch_size, split_type='train', use_features=self.args.use_features, low_shot=self.args.low_shot, percentage=self.args.percentage)
        self.logger.info(f'Loading Training dataloader done.')
        if self.args.val_classes:
            self.setup_proxy_validation()
            return
        self.data_loader['test_zsl'] = utils.load_data(Feeder, self.args, self.unseen_classes, utils.init_seed, self.args.test_batch_size, split_type='test_zsl', use_features=self.args.use_features, low_shot=self.args.low_shot, percentage=self.args.percentage)
        self.logger.info(f'Loading ZSL Testing dataloader done.')
        self.data_loader['test_gzsl'] = utils.load_data(Feeder, self.args, self.unseen_classes, utils.init_seed, self.args.test_batch_size, split_type='test_gzsl', use_features=self.args.use_features, low_shot=self.args.low_shot, percentage=self.args.percentage)
        self.logger.info(f'Loading GZSL Testing dataloader done.')
        self.train_loader_iter = utils.cycle(self.data_loader['train'])
        self.zsl_loader  = self.data_loader['test_zsl']
        self.gzsl_loader = self.data_loader['test_gzsl']
    
    def setup_proxy_validation(self):
        # Split before the first loader iteration, including its negative sampling.
        n = self.args.val_classes
        if (not self.args.use_features or self.args.setting != 'ZSL'
                or not 2 <= n <= len(self.seen_classes) - 2):
            raise ValueError("Proxy validation needs precomputed ZSL and at least two classes per side")
        rng = np.random.default_rng(self.args.split_seed)
        self.excluded_classes = self.unseen_classes
        self.unseen_classes = sorted(rng.choice(self.seen_classes, n, replace=False).tolist())
        self.seen_classes = [c for c in self.seen_classes if c not in self.unseen_classes]
        train = self.data_loader['train'].dataset
        val = copy.copy(train)
        labels = np.asarray(train.label).reshape(-1)
        for dataset, classes in ((val, self.unseen_classes), (train, self.seen_classes)):
            mask = np.isin(labels, classes)
            dataset.data = dataset.data[mask]
            dataset.label = labels[mask]
            dataset.sample_name = np.asarray(dataset.sample_name)[mask].tolist()
            if set(dataset.label) != set(classes):
                raise ValueError("Missing classes in proxy split")
        val.split_type = 'validation'
        self.train_label_dict = dict(zip(self.seen_classes, np.eye(len(self.seen_classes), dtype=int).tolist()))
        self.test_zsl_label_dict = dict(zip(self.unseen_classes, np.eye(n, dtype=int).tolist()))
        self.train_loader_iter = utils.cycle(self.data_loader['train'])
        self.zsl_loader = torch.utils.data.DataLoader(val, batch_size=self.args.test_batch_size,
                                                     num_workers=self.args.num_worker, worker_init_fn=utils.init_seed)
        self.logger.info(f"Proxy validation classes={self.unseen_classes} split_seed={self.args.split_seed}")

    def load_mapping_model(self):
        self.mapping_model = MappingNet(args=self.args)
        self.logger.info(f'Loading mapping network done.')
        self.logger.info(f"Reconstruction={self.args.recon} samples={self.args.recon_samples}")
        self.logger.info(f"ACR={self.args.acr} fixed_alpha={self.args.s2t_weight} gamma={self.args.acr_gamma}")
        if self.args.recon in ('r4', 'r5') or self.args.acr != 'fixed':
            self.mapping_model.set_recon_targets(self.data_loader['train'].dataset, self.seen_classes)
        if self.args.acr != 'fixed':
            weights = dict(zip(self.seen_classes, self.mapping_model.acr_alpha.tolist()))
            self.logger.info(f"Skeleton-to-text alpha per training class={weights}")
        self.mapping_model.cuda()
        self.mapping_model.train()
        self.optimizer_mapping = optim.AdamW(self.mapping_model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        self.logger.info(f'Loading mapping network optimizer done.')
    
    def load_prototypes(self):
        if self.args.setting == 'ZSL':
            self.args.mixed_weights = self.args.mixed_weights[0]
        elif self.args.setting == 'GZSL':
            self.args.mixed_weights = self.args.mixed_weights[1]
        else:
            raise NotImplementedError(f'Setting {self.args.setting} not implemented.')
        self.args.mixed_weights *= {'fuse': 1, 'off': 0, 'repel': -1}[self.args.neighbor_mode]
        self.logger.info(f"Neighbor mode={self.args.neighbor_mode} weight={self.args.mixed_weights}")
        # load semantics prototypes
        semantic_embeddings = self.mapping_model.class_embeddings  # (60, token, 768*2) 
        # load seen & unseen semantics similarity
        semantic_embeddings_mean = semantic_embeddings.mean(1)  # (60, 768*2)
        self.text_similarity = F.cosine_similarity(semantic_embeddings_mean.unsqueeze(1), semantic_embeddings_mean.unsqueeze(0), dim=-1)  # (60, 60)
        if self.args.val_classes:
            self.text_similarity[:, self.excluded_classes] = -torch.inf
        self.topk_similarity_indices = torch.topk(self.text_similarity, k=self.args.topk+1, dim=-1).indices[:, 1:]  # (60, topk) except itself
        self.topk_similarity_values = torch.topk(self.text_similarity, k=self.args.topk+1, dim=-1).values[:, 1:]  # (60, topk)  except itself
        # computing neighbor semantics
        self.attuned_semantics = torch.zeros(semantic_embeddings.size(), device=semantic_embeddings.device)  # seen+unseen token 768*2
        for k in range(self.args.topk):
            topi_semantics = torch.zeros(self.attuned_semantics.size(),device=semantic_embeddings.device)  # seen+unseen token 768*2
            for i in range(self.attuned_semantics.shape[0]):
                topi_semantics[i] = (self.topk_similarity_values[i, k] * semantic_embeddings[self.topk_similarity_indices[i, k], :, :]).unsqueeze(0)
            self.attuned_semantics += self.args.mixed_weights / self.args.topk * topi_semantics  # seen+unseen token 768*2
        self.attuned_semantics += semantic_embeddings # seen+unseen token 768*2
        if self.args.graph_eval:
            from utils.neighbor_graph import build_graphs
            self.graphs = build_graphs(
                semantic_embeddings, self.attuned_semantics, self.text_similarity,
                self.topk_similarity_indices, self.topk_similarity_values,
                self.seen_classes, self.unseen_classes, self.args.mixed_weights,
                mutual=self.args.graph_eval == 'mutual')
            self.primary = 'd5' if self.args.graph_eval == 'mutual' else 'd0'
            self.attuned_semantics = self.graphs[self.primary].text
            self.alternatives = {k: g for k, g in self.graphs.items() if k != self.primary}
            self.extra_errors = {k: [] for k in self.alternatives}
            for name, graph in self.graphs.items():
                changed = [self.unseen_classes[i] for i in graph.changed]
                self.logger.info(f"{name} changed candidates={changed}")
        self.logger.info(f'Attuned Semantics Successfully.')
    
    def train_learning_phase(self):
        ###### ---- Phase 1: Neighbor-aware Semantic Learning ---- #####
        avg_loss, avg_mu, avg_logvar, avg_recon = 0., 0., 0., 0.
        scale_name = "class_std" if self.args.cda else "logvar"
        for nb_iter in range(1, self.args.align_iter+ 1):
            gt_motion, label_idx, _, _,  _ = next(self.train_loader_iter)
            gt_motion = gt_motion.cuda().float() # (bs, 2, 16, 512)
            label_idx = label_idx.cuda() # (bs, )
            true_label_array = torch.tensor([self.train_label_dict[l.item()] for l in label_idx]).cuda()
            # train
            metrics = self.mapping_model.forward_phase1(gt_motion, self.attuned_semantics, self.seen_classes, torch.argmax(true_label_array, dim=1))  # (bs, 2, 16, 512)
            # Combined loss
            loss = metrics['loss']
            loss_mu = metrics['loss_mu']
            loss_logvar = metrics['loss_scale']
            loss_recon = metrics['loss_recon']
            self.optimizer_mapping.zero_grad()
            loss.backward()
            self.optimizer_mapping.step()
            avg_loss += loss.item()
            avg_mu += loss_mu.item()
            avg_logvar += loss_logvar.item()
            avg_recon += loss_recon.item()
            # print
            if nb_iter % self.args.print_iter ==  0 :
                avg_loss /= self.args.print_iter
                avg_mu /= self.args.print_iter
                avg_logvar /= self.args.print_iter
                avg_recon /= self.args.print_iter
                self.logger.info(f"Train Phase 1. Iter {nb_iter} : Loss. {avg_loss:.5f} \t Loss_mu. {avg_mu:.5f} \t Loss_{scale_name}. {avg_logvar:.5f} \t Loss_Recon. {avg_recon:.5f}")
                avg_loss, avg_mu, avg_logvar, avg_recon = 0., 0., 0., 0.
        self.logger.info(f'Phase 1: Neighbor-aware Semantic Learning Done.')


    def train_deciding_phase(self):
        ###### ---- Phase 2: Open-form Flow Deciding ---- #####
        avg_loss, avg_fm, avg_fm_con = 0., 0., 0.
        if self.args.ccf:
            self.logger.info(f"CCF sampling={self.args.ccf_sampling} keep_conflow={self.args.ccf_keep_conflow} negatives={self.args.ccf_negatives} temperature={self.args.ccf_temperature} weight={self.args.ccf_weight}")
        ccf_sum = margin_sum = win_sum = 0.
        steps = 0
        for nb_iter in range(self.args.align_iter+ 1, self.args.total_iter+ 1):
            gt_motion, label_idx, gt_motion_contrastive, label_idx_contrastive, _ = next(self.train_loader_iter)
            gt_motion = gt_motion.cuda().float() # (bs, 2, 16, 512)
            gt_motion_contrastive = gt_motion_contrastive.cuda().float() # (bs, 2, 16, 512)
            label_idx = label_idx.cuda() # (bs, )
            label_idx_contrastive = label_idx_contrastive.cuda() # (bs, )
            true_label_array = torch.tensor([self.train_label_dict[l.item()] for l in label_idx]).cuda()
            true_label_array_contrastive = torch.tensor([self.train_label_dict[l.item()] for l in label_idx_contrastive]).cuda()
            # train
            metrics = self.mapping_model.forward_phase2(gt_motion, gt_motion_contrastive, torch.argmax(true_label_array, dim=1), torch.argmax(true_label_array_contrastive, dim=1), self.seen_classes, self.attuned_semantics)  
            # Combined loss
            loss = metrics['loss'] 
            loss_fm = metrics['loss_flow_matching']
            if self.args.ccf:
                ccf_sum += metrics['loss_ccf'].item()
                margin_sum += metrics['ccf_margin'].item()
                win_sum += metrics['ccf_win_rate'].item()
            if 'loss_flow_matching_contrastive' in metrics:
                avg_fm_con += metrics['loss_flow_matching_contrastive'].item()
            steps += 1
            self.optimizer_mapping.zero_grad()
            loss.backward()
            self.optimizer_mapping.step()
            avg_loss += loss.item()
            avg_fm += loss_fm.item()
            # print
            if nb_iter % self.args.print_iter ==  0 :
                msg = f"Train Phase 2. Iter {nb_iter} Loss {avg_loss/steps:.6f} FM {avg_fm/steps:.6f}"
                if self.args.ccf:
                    msg += (f" CCF {ccf_sum/steps:.6f} Margin {margin_sum/steps:.6g}"
                            f" CandidateWin {win_sum/steps:.2%}")
                if not self.args.ccf or self.args.ccf_keep_conflow:
                    msg += f" FM Con {avg_fm_con/steps:.6f}"
                self.logger.info(msg)
                ccf_sum = margin_sum = win_sum = 0.
                steps = 0
                avg_loss, avg_fm, avg_fm_con = 0., 0., 0.

            # test
            if nb_iter % self.args.eval_iter==0:
                if self.args.setting == 'ZSL':
                    self.test_zsl(nb_iter)
                elif self.args.setting == 'GZSL':
                    self.test_gzsl(nb_iter)
                elif self.args.setting == 'All':
                    self.test_zsl(nb_iter)
                    self.test_gzsl(nb_iter)
                else:
                    raise NotImplementedError(f'Setting {self.args.setting} not implemented.')
        
        # print best accuracy
        self.print_best_accuracy()


    def test_zsl(self, nb_iter):
        self.mapping_model.eval()
        total_samples = 0
        correct_predictions = 0
        collect = self.args.diagnose and nb_iter >= self.args.total_iter - 5 * self.args.eval_iter
        errors = []
        extra = {k: [] for k in self.alternatives}
        for batch_idx, (gt_motion, label_idx, _, _, _) in enumerate(self.zsl_loader):
            with torch.no_grad():
                gt_motion = gt_motion.cuda().float() # (bs, 2, 16, 512)
                true_label_array = torch.tensor([self.test_zsl_label_dict[l.item()] for l in label_idx]).cuda()
                # calculate accuracy -- velocity error
                labels = torch.argmax(true_label_array, dim=1)
                res_dis = self.mapping_model.predict_zsl(
                    gt_motion, self.unseen_classes, self.attuned_semantics, labels,
                    alternatives=self.alternatives if collect else None)
                if collect:
                    errors.append(res_dis['candidate_mse'].cpu().numpy())
                    for k in extra:
                        extra[k].append(res_dis[k].cpu().numpy())
                predictions = res_dis['predictions_idx']  # (bs,)
                correct_predictions += (predictions == labels).sum().item()
                total_samples += gt_motion.size(0)
        if collect:
            self.diagnostic_errors.append(np.concatenate(errors))
            for k in extra:
                self.extra_errors[k].append(np.concatenate(extra[k]))
            if nb_iter == self.args.total_iter:
                self.save_diagnostics()
        accuracy_zsl = 100 * correct_predictions / total_samples
        # update best accuracy
        self.best_accuracy[0] = max(self.best_accuracy[0], accuracy_zsl)
        self.logger.info(f"Iter {nb_iter}: ZSL Accuracy: {accuracy_zsl:.2f}% ")
        self.mapping_model.train()
    
    def save_diagnostics(self):
        # The proxy loader is sequential; only read validation labels/features after inference.
        dataset = self.zsl_loader.dataset
        ids = self.unseen_classes
        centers = np.stack([dataset.data[dataset.label == c].mean(axis=0) for c in ids])
        out = Path(self.args.out_dir)
        common = dict(labels=dataset.label, classes=ids, centers=centers,
                      raw=self.mapping_model.class_embeddings[ids].mean(1).cpu().numpy(),
                      weight=self.args.mixed_weights, seed=self.args.seed, split=self.args.split_seed,
                      steps=np.arange(self.args.total_iter - 5*self.args.eval_iter,
                                      self.args.total_iter + 1, self.args.eval_iter))
        if self.graphs:
            # Store only inference modules, excluding the large frozen CLIP model.
            weights = {k: module.state_dict() for k, module in (
                ('motion_encoder', self.mapping_model.motion_encoder),
                ('semantic_encoder', self.mapping_model.semantic_encoder),
                ('velocity_predictor', self.mapping_model.velocity_predictor))}
            temp = out / 'final.tmp.pt'
            torch.save(dict(weights=weights, step=self.args.total_iter, classes=ids,
                            seen=self.seen_classes, args=vars(self.args),
                            raw_text=self.mapping_model.class_embeddings.cpu()), temp)
            temp.replace(out / 'final.pt')
        for mode, graph in (self.graphs or {self.args.neighbor_mode: None}).items():
            folder = out / mode if graph else out
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / 'diagnostics.tmp.npz'
            text = graph.text if graph else self.attuned_semantics
            edges = graph.neighbors if graph else self.topk_similarity_indices
            scores = graph.similarity if graph else self.topk_similarity_values
            gate = graph.gate if graph else torch.ones_like(scores)
            np.savez_compressed(
                tmp, **common, mode=mode, errors=np.stack(self.extra_errors[mode]
                    if mode in self.alternatives else self.diagnostic_errors),
                attuned=text[ids].mean(1).cpu().numpy(), neighbors=edges[ids].cpu().numpy(),
                similarity=scores[ids].cpu().numpy(), gate=gate[ids].cpu().numpy())
            tmp.replace(folder / 'diagnostics.npz')

    def test_gzsl(self, nb_iter):
        self.mapping_model.eval()
        total_samples = 0
        correct_predictions = 0
        label_statistics = []
        pred_list = []
        for batch_idx, (gt_motion, label_idx, _, _, _) in enumerate(self.gzsl_loader):
            with torch.no_grad():
                gt_motion = gt_motion.cuda().float() # (bs, 2, 16, 512)
                true_label_array = torch.tensor([self.test_gzsl_label_dict[l.item()] for l in label_idx]).cuda()
                # calculate accuracy -- velocity error
                res_dis = self.mapping_model.predict_gzsl(gt_motion, self.seen_classes, self.unseen_classes, self.attuned_semantics)
                labels = torch.argmax(true_label_array, dim=1)
                predictions = res_dis['predictions_idx']  # (bs, num_noise)
                correct_predictions += (predictions == labels).sum().item()
                label_statistics.append(labels.cpu().numpy())  # 记录标签统计
                pred_list.append(predictions.cpu().numpy())  # (bs, n)
                total_samples += gt_motion.size(0)

        # store statistics 
        label_statistics = np.concatenate(label_statistics, axis=0)  # n
        pred_list = np.concatenate(pred_list, axis=0)  # n
        # gzsl
        seen_total_samples, unseen_total_samples = 0, 0
        seen_correct_samples, unseen_correct_samples = 0, 0
        for ture_label, pred_label in zip(label_statistics, pred_list):
            if ture_label in self.seen_classes:
                seen_total_samples += 1
                if ture_label == pred_label:
                    seen_correct_samples += 1
            else:
                unseen_total_samples += 1
                if ture_label == pred_label:
                    unseen_correct_samples += 1
        seen_accuracy = 100 * seen_correct_samples / seen_total_samples if seen_total_samples > 0 else 0
        unseen_accuracy = 100 * unseen_correct_samples / unseen_total_samples if unseen_total_samples > 0 else 0
        if (seen_accuracy + unseen_accuracy) > 0:
            harmonic_mean = 2 * (seen_accuracy * unseen_accuracy) / (seen_accuracy + unseen_accuracy)
        else:
            harmonic_mean = 0
        self.logger.info(f"Iter {nb_iter}: Seen Accuracy: {seen_accuracy:.2f}% \t Unseen Accuracy: {unseen_accuracy:.2f}% \t Harmonic Mean: {harmonic_mean:.2f}%")
        # store best model
        if harmonic_mean > self.best_accuracy[3]:
            # update best accuracy
            self.best_accuracy[1] = seen_accuracy
            self.best_accuracy[2] = unseen_accuracy
            self.best_accuracy[3] = harmonic_mean
        self.mapping_model.train()


    def print_best_accuracy(self):
        if self.args.setting == 'ZSL':
            self.logger.info(f'Best ZSL Results: {self.best_accuracy[0]:.2f}%')
        elif self.args.setting == 'GZSL':
            self.logger.info(f'Best GZSL Results: Seen: {self.best_accuracy[1]:.2f}% Unseen: {self.best_accuracy[2]:.2f}% H: {self.best_accuracy[3]:.2f}%')
        else:
            raise NotImplementedError(f'Setting {self.args.setting} not implemented.')
    
    def train(self):
        self.train_learning_phase()
        self.train_deciding_phase()
        
                
        

    
    


   
   
    