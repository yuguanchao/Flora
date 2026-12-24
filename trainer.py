import torch
import os
import torch.optim as optim
from torch.nn import functional as F
import numpy as np
from models.fm import MappingNet
import utils.utils as utils
from utils.competence import load_competence_classes
from utils.atoms import load_atom_sets, jaccard_similarity_matrix
from utils.clusters import load_manual_clusters, make_cluster_prototypes

class Trainer:
    def __init__(self, args):
        self.args = args
        self.cluster_enabled = False
        ##### ---- Logger ---- #####
        self.logger = utils.get_logger(self.args.out_dir)
        self.logger.info(f'Training Flora on {args.task_name} dataset.')
        ##### ---- Task ---- #####
        self.load_task()
        self._prepare_expert_competence()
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

    @staticmethod
    def _one_hot_dict(classes):
        label_dict = {}
        for idx, class_id in enumerate(classes):
            row = [0] * len(classes)
            row[idx] = 1
            label_dict[class_id] = row
        return label_dict

    def _prepare_expert_competence(self):
        """Restrict a masked expert to classes it has sufficient body parts to judge."""
        self.train_classes = list(self.seen_classes)
        self.eval_unseen_classes = list(self.unseen_classes)
        self.competence_active = False
        if self.args.mask_mode == 'none':
            return
        allowed = load_competence_classes(
            getattr(self.args, 'competence_path', None), self.args.mask_mode, self.num_classes
        )
        if allowed is None:
            self.logger.info(f"No competence entry for mask_mode={self.args.mask_mode}; using all classes.")
            return
        allowed_set = set(allowed)
        self.train_classes = [c for c in self.seen_classes if c in allowed_set]
        self.eval_unseen_classes = [c for c in self.unseen_classes if c in allowed_set]
        if not self.train_classes:
            raise ValueError("Competence filter leaves no training classes for mask '{}'".format(self.args.mask_mode))
        if not self.eval_unseen_classes:
            raise ValueError("Competence filter leaves no unseen classes for mask '{}'".format(self.args.mask_mode))
        if self.args.setting != 'ZSL':
            raise NotImplementedError(
                "Competence-filtered experts currently support setting=ZSL only; "
                "the GZSL domain gate has not been defined on a restricted class set."
            )
        self.train_label_dict = self._one_hot_dict(self.train_classes)
        self.competence_active = True
        self.logger.info(
            "Competence filter '{}': {} seen classes for training, {} unseen classes for evaluation.".format(
                self.args.mask_mode, len(self.train_classes), len(self.eval_unseen_classes)
            )
        )

    def load_data(self):
        Feeder = utils.import_class(self.args.feeder)
        self.data_loader = dict()
        train_allowed = self.train_classes if self.competence_active else None
        self.data_loader['train'] = utils.load_data(Feeder, self.args, self.unseen_classes, utils.init_seed, self.args.train_batch_size, split_type='train', use_features=self.args.use_features, low_shot=self.args.low_shot, percentage=self.args.percentage, allowed_classes=train_allowed)
        self.logger.info(f'Loading Training dataloader done.')
        # Important: ZSL test must contain EVERY unseen-class sample.  A
        # competence-filtered expert only restricts its candidate class columns;
        # it may not know which samples are "eligible" from the ground-truth label.
        self.data_loader['test_zsl'] = utils.load_data(Feeder, self.args, self.unseen_classes, utils.init_seed, self.args.test_batch_size, split_type='test_zsl', use_features=self.args.use_features, low_shot=self.args.low_shot, percentage=self.args.percentage)
        self.logger.info(f'Loading ZSL Testing dataloader done.')
        self.data_loader['test_gzsl'] = utils.load_data(Feeder, self.args, self.unseen_classes, utils.init_seed, self.args.test_batch_size, split_type='test_gzsl', use_features=self.args.use_features, low_shot=self.args.low_shot, percentage=self.args.percentage)
        self.logger.info(f'Loading GZSL Testing dataloader done.')
        self.train_loader_iter = utils.cycle(self.data_loader['train'])
        self.zsl_loader  = self.data_loader['test_zsl']
        self.gzsl_loader = self.data_loader['test_gzsl']

    def load_mapping_model(self):
        self.mapping_model = MappingNet(args=self.args)
        self.logger.info(f'Loading mapping network done.')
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
        semantic_embeddings = self.mapping_model.class_embeddings  # (60, token, 768*2)
        cluster_path = getattr(self.args, 'cluster_path', None)
        if cluster_path is not None:
            # Manual-cluster pilot: remove Flora's top-k neighbor smoothing
            # completely. Class anchors stay raw; a cluster prototype adds a
            # coarse target, and the deciding phase adds a same-cluster margin.
            if getattr(self.args, 'neighbor_mode', 'text') != 'text':
                raise ValueError("--cluster-path cannot be combined with --neighbor-mode other than text")
            if self.args.mask_mode != 'none' or self.competence_active:
                raise NotImplementedError("--cluster-path is currently supported only for the full expert (mask_mode=none)")
            class_to_cluster, cluster_members = load_manual_clusters(cluster_path, semantic_embeddings.shape[0])
            train_clusters = {class_to_cluster[c] for c in self.train_classes}
            empty_for_training = [k for k in range(len(cluster_members)) if k not in train_clusters]
            if empty_for_training:
                raise ValueError(
                    "Every manual cluster needs at least one training class; "
                    "clusters with no seen/training class: {}".format(empty_for_training)
                )
            self.attuned_semantics = semantic_embeddings.clone()
            self.cluster_members = cluster_members
            self.class_to_cluster = torch.tensor(
                class_to_cluster, dtype=torch.long, device=semantic_embeddings.device
            )
            self.cluster_prototypes = make_cluster_prototypes(semantic_embeddings, cluster_members)
            self.cluster_enabled = True
            self.logger.info(
                "Semantic mode: manual clusters from {} ({} clusters; neighbor aggregation disabled; "
                "class anchors = raw class text features).".format(cluster_path, len(cluster_members))
            )
            self.logger.info("Cluster sizes: {}.".format([len(m) for m in cluster_members]))
            self.logger.info(
                "Cluster losses: coarse align weight={} (phase 1), margin weight={}, relative margin={} (phase 2).".format(
                    self.args.cluster_align_weight, self.args.cluster_margin_weight, self.args.cluster_margin
                )
            )
            return
        semantic_embeddings_mean = semantic_embeddings.mean(1)  # (60, 768*2)
        text_similarity = F.cosine_similarity(
            semantic_embeddings_mean.unsqueeze(1), semantic_embeddings_mean.unsqueeze(0), dim=-1
        )
        self.text_similarity = text_similarity  # diagnostic/reference graph
        neighbor_mode = getattr(self.args, 'neighbor_mode', 'text')
        if neighbor_mode == 'atom':
            atom_sets = load_atom_sets(self.args.atom_path, semantic_embeddings.shape[0])
            atom_sim = torch.from_numpy(jaccard_similarity_matrix(atom_sets)).to(semantic_embeddings.device)
            # The tiny text-cosine term is only a deterministic tie breaker.  It
            # does not make this a hybrid model; the selected neighbor is driven
            # by atom-set Jaccard overlap.
            similarity = atom_sim + 1e-6 * text_similarity
            self.atom_similarity = atom_sim
            self.logger.info(
                "Neighbor source: atom Jaccard ({} classes, {} unique atoms).".format(
                    len(atom_sets), len(set().union(*atom_sets))
                )
            )
        elif neighbor_mode == 'text':
            similarity = text_similarity
        elif neighbor_mode == 'shuffle':
            if self.args.mask_mode != 'none' or self.competence_active:
                raise NotImplementedError("--neighbor-mode shuffle is supported only for the full expert (mask_mode=none)")
            similarity = text_similarity  # weights remain the original text-cosine top-k weights
        else:
            raise ValueError("Unknown neighbor_mode: {}".format(neighbor_mode))
        neighbor_weight_source = getattr(self.args, 'neighbor_weight_source', 'selected')
        if neighbor_weight_source not in ('selected', 'text'):
            raise ValueError("Unknown neighbor_weight_source: {}".format(neighbor_weight_source))
        if neighbor_mode in ('text', 'shuffle') and neighbor_weight_source == 'text':
            # no-op: the text weight vector is also the baseline weight in these modes
            neighbor_weight_source = 'selected'
        self.neighbor_similarity = similarity

        def topk_excluding_self(sim, k):
            masked = sim.clone()
            masked.fill_diagonal_(float('-inf'))
            values, indices = torch.topk(masked, k=k, dim=-1)
            return values, indices

        if self.competence_active:
            # Build the semantic neighborhood only inside this expert's
            # competent classes; otherwise an upper-body expert could still
            # borrow context from a leg-dominant class it is not meant to judge.
            allowed_ids = sorted(set(self.train_classes) | set(self.eval_unseen_classes))
            allowed = torch.tensor(allowed_ids, dtype=torch.long, device=semantic_embeddings.device)
            scoped_embeddings = semantic_embeddings[allowed]  # (M, token, 768*2)
            scoped_similarity = similarity[allowed][:, allowed]
            k = self.args.topk
            if k >= len(allowed_ids):
                raise ValueError("topk={} must be smaller than competent class count {}".format(k, len(allowed_ids)))
            topk_values, topk_indices = topk_excluding_self(scoped_similarity, k)
            if neighbor_weight_source == 'text':
                topk_values = text_similarity[allowed][:, allowed].gather(1, topk_indices)
            attuned_scoped = scoped_embeddings.clone()
            neighbor_part = torch.zeros_like(scoped_embeddings)
            for j in range(k):
                neighbor_part += (self.args.mixed_weights / k) * topk_values[:, j].view(-1, 1, 1) * scoped_embeddings[topk_indices[:, j]]
            attuned_scoped = attuned_scoped + neighbor_part
            self.attuned_semantics = semantic_embeddings.clone()
            self.attuned_semantics[allowed] = attuned_scoped
        else:
            # Original Flora neighbor-aware semantics over all 60 classes.
            topk_values, topk_indices = topk_excluding_self(similarity, self.args.topk)
            if neighbor_weight_source == 'text':
                topk_values = text_similarity.gather(1, topk_indices)
            neighbor_source = semantic_embeddings
            if neighbor_mode == 'shuffle':
                # Random-neighbor control. Keep each class's original top-k weights
                # and the norm of the neighbor feature it replaces; change only
                # which class supplies the neighbour. Avoid the original top-k
                # and the class itself when sampling, so the control truly differs
                # from the semantic-neighbor baseline.
                original_topk_indices = topk_indices.detach().cpu().numpy()
                rng = np.random.default_rng(int(getattr(self.args, 'shuffle_neighbor_seed', 0)))
                shuffled = np.empty_like(original_topk_indices)
                num_classes = semantic_embeddings.shape[0]
                for class_i in range(num_classes):
                    excluded = set(original_topk_indices[class_i].tolist()) | {class_i}
                    pool = np.array([c for c in range(num_classes) if c not in excluded], dtype=np.int64)
                    if self.args.topk > len(pool):
                        raise ValueError("topk={} is too large for random-neighbor control with {} classes".format(
                            self.args.topk, num_classes
                        ))
                    shuffled[class_i] = rng.choice(pool, size=self.args.topk, replace=False)
                shuffled_indices = torch.as_tensor(shuffled, dtype=torch.long, device=semantic_embeddings.device)
                original_features = semantic_embeddings[topk_indices]  # (C, k, token, dim)
                random_features = semantic_embeddings[shuffled_indices]  # (C, k, token, dim)
                original_norm = original_features.flatten(start_dim=2).norm(dim=-1)  # (C, k)
                random_norm = random_features.flatten(start_dim=2).norm(dim=-1)  # (C, k)
                norm_scale = original_norm / (random_norm + 1e-8)
                neighbor_source = random_features * norm_scale.unsqueeze(-1).unsqueeze(-1)
                self.original_text_topk_indices = topk_indices.detach().cpu()
                topk_indices = shuffled_indices
                self.shuffle_neighbor_indices = shuffled_indices.detach().cpu()
                self.logger.info(
                    "Neighbor source: random-neighbor control (seed={}, original text weights kept, "
                    "feature norms matched, sampled outside original top-k).".format(
                        getattr(self.args, 'shuffle_neighbor_seed', 0)
                    )
                )
            self.topk_similarity_indices = topk_indices
            self.topk_similarity_values = topk_values
            neighbor_part = torch.zeros_like(semantic_embeddings)
            for j in range(self.args.topk):
                neighbor_feature = neighbor_source[:, j] if neighbor_source.dim() == 4 else neighbor_source[topk_indices[:, j]]
                neighbor_part += (self.args.mixed_weights / self.args.topk) * topk_values[:, j].view(-1, 1, 1) * neighbor_feature
            self.attuned_semantics = semantic_embeddings + neighbor_part
        if neighbor_mode == 'atom':
            text_masked = text_similarity.clone()
            text_masked.fill_diagonal_(float('-inf'))
            text_top1 = text_masked.argmax(dim=1)
            atom_masked = similarity.clone()
            atom_masked.fill_diagonal_(float('-inf'))
            atom_top1 = atom_masked.argmax(dim=1)
            changed = int((text_top1 != atom_top1).sum().item())
            self.logger.info("Atom neighbors differ from text top-1 for {}/{} classes.".format(changed, len(atom_top1)))
            self.logger.info("Neighbor weight source: {}.".format(neighbor_weight_source))
        self.logger.info(f'Attuned Semantics Successfully.')

    def train_learning_phase(self):
        ###### ---- Phase 1: Neighbor-aware Semantic Learning ---- #####
        avg_loss, avg_mu, avg_logvar, avg_recon = 0., 0., 0., 0.
        avg_cluster_mu, avg_cluster_logvar = 0., 0.
        for nb_iter in range(1, self.args.align_iter+ 1):
            gt_motion, label_idx, _, _,  _ = next(self.train_loader_iter)
            gt_motion = gt_motion.cuda().float() # (bs, 2, 16, 512)
            label_idx = label_idx.cuda() # (bs, )
            true_label_array = torch.tensor([self.train_label_dict[l.item()] for l in label_idx]).cuda()
            # train
            cluster_kwargs = {}
            if self.cluster_enabled:
                cluster_kwargs = dict(
                    cluster_prototypes=self.cluster_prototypes,
                    class_to_cluster=self.class_to_cluster,
                    cluster_align_weight=self.args.cluster_align_weight,
                )
            metrics = self.mapping_model.forward_phase1(
                gt_motion, self.attuned_semantics, self.train_classes,
                torch.argmax(true_label_array, dim=1), **cluster_kwargs
            )  # (bs, 2, 16, 512)
            # Combined loss
            loss = metrics['loss']
            loss_mu = metrics['loss_mu']
            loss_logvar = metrics['loss_log_var']
            loss_recon = metrics['loss_recon']
            self.optimizer_mapping.zero_grad()
            loss.backward()
            self.optimizer_mapping.step()
            avg_loss += loss.item()
            avg_mu += loss_mu.item()
            avg_logvar += loss_logvar.item()
            avg_recon += loss_recon.item()
            if self.cluster_enabled:
                avg_cluster_mu += metrics['loss_cluster_mu'].item()
                avg_cluster_logvar += metrics['loss_cluster_logvar'].item()
            # print
            if nb_iter % self.args.print_iter ==  0 :
                avg_loss /= self.args.print_iter
                avg_mu /= self.args.print_iter
                avg_logvar /= self.args.print_iter
                avg_recon /= self.args.print_iter
                self.logger.info(f"Train Phase 1. Iter {nb_iter} : Loss. {avg_loss:.5f} \t Loss_mu. {avg_mu:.5f} \t Loss_logvar. {avg_logvar:.5f} \t Loss_Recon. {avg_recon:.5f}")
                if self.cluster_enabled:
                    avg_cluster_mu /= self.args.print_iter
                    avg_cluster_logvar /= self.args.print_iter
                    self.logger.info(
                        f"Train Phase 1 cluster coarse. Iter {nb_iter} : Loss_cluster_mu. {avg_cluster_mu:.5f} "
                        f"\t Loss_cluster_logvar. {avg_cluster_logvar:.5f}"
                    )
                    avg_cluster_mu, avg_cluster_logvar = 0., 0.
                avg_loss, avg_mu, avg_logvar, avg_recon = 0., 0., 0., 0.
        self.logger.info(f'Phase 1: Neighbor-aware Semantic Learning Done.')


    def train_deciding_phase(self):
        ###### ---- Phase 2: Open-form Flow Deciding ---- #####
        avg_loss, avg_fm, avg_fm_con = 0., 0., 0.
        avg_cluster_margin = 0.
        for nb_iter in range(self.args.align_iter+ 1, self.args.total_iter+ 1):
            gt_motion, label_idx, gt_motion_contrastive, label_idx_contrastive, _ = next(self.train_loader_iter)
            gt_motion = gt_motion.cuda().float() # (bs, 2, 16, 512)
            gt_motion_contrastive = gt_motion_contrastive.cuda().float() # (bs, 2, 16, 512)
            label_idx = label_idx.cuda() # (bs, )
            label_idx_contrastive = label_idx_contrastive.cuda() # (bs, )
            true_label_array = torch.tensor([self.train_label_dict[l.item()] for l in label_idx]).cuda()
            true_label_array_contrastive = torch.tensor([self.train_label_dict[l.item()] for l in label_idx_contrastive]).cuda()
            # train
            margin_kwargs = {}
            if self.cluster_enabled:
                margin_kwargs = dict(
                    cluster_members=self.cluster_members,
                    class_to_cluster=self.class_to_cluster,
                    cluster_margin_weight=self.args.cluster_margin_weight,
                    cluster_margin=self.args.cluster_margin,
                )
            metrics = self.mapping_model.forward_phase2(
                gt_motion, gt_motion_contrastive,
                torch.argmax(true_label_array, dim=1), torch.argmax(true_label_array_contrastive, dim=1),
                self.train_classes, self.attuned_semantics, **margin_kwargs,
            )
            # Combined loss
            loss = metrics['loss']
            loss_fm = metrics['loss_flow_matching']
            loss_fm_con = metrics['loss_flow_matching_contrastive']
            self.optimizer_mapping.zero_grad()
            loss.backward()
            self.optimizer_mapping.step()
            avg_loss += loss.item()
            avg_fm += loss_fm.item()
            avg_fm_con += loss_fm_con.item()
            if self.cluster_enabled:
                avg_cluster_margin += metrics['loss_cluster_margin'].item()
            # print
            if nb_iter % self.args.print_iter ==  0 :
                avg_loss /= self.args.print_iter
                avg_fm /= self.args.print_iter
                avg_fm_con /= self.args.print_iter
                self.logger.info(f"Train Phase 3. Iter {nb_iter} : Loss. {avg_loss:.5f} \t Loss FM. {avg_fm:.5f} \t Loss FM Con. {avg_fm_con:.5f}")
                if self.cluster_enabled:
                    avg_cluster_margin /= self.args.print_iter
                    self.logger.info(f"Train Phase 3 cluster margin. Iter {nb_iter} : Loss_cluster_margin. {avg_cluster_margin:.5f}")
                    avg_cluster_margin = 0.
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
        mse_errors = []
        raw_label_list = []
        index_list = []
        for batch_idx, (gt_motion, label_idx, _, _, sample_index) in enumerate(self.zsl_loader):
            with torch.no_grad():
                gt_motion = gt_motion.cuda().float() # (bs, 2, 16, 512)
                # Scores are computed for ALL unseen samples, including samples
                # whose true class is outside this expert's competent set.
                # Otherwise the test-time gate would implicitly know the label.
                res_dis = self.mapping_model.predict_zsl(gt_motion, self.eval_unseen_classes, self.attuned_semantics, None)
                mse_errors.append(res_dis['mse_error'].detach().float().cpu())
                raw_label_list.append(label_idx.detach().long().cpu())
                index_list.append(sample_index.detach().long().cpu())
        errors = torch.cat(mse_errors, dim=0).numpy()
        raw_labels = torch.cat(raw_label_list, dim=0).numpy()
        indices_all = torch.cat(index_list, dim=0).numpy()
        eval_classes = np.asarray(self.eval_unseen_classes, dtype=np.int64)
        pred_raw = eval_classes[errors.argmin(axis=1)]
        eligible = np.isin(raw_labels, eval_classes)
        # Diagnostic standalone accuracy: only on samples whose true class is in
        # the expert's competent candidate set.  It is NOT used by the cascade.
        accuracy_zsl = 100.0 * float((pred_raw[eligible] == raw_labels[eligible]).mean()) if eligible.any() else 0.0
        # update best accuracy and keep the score matrix for reranking analysis
        if accuracy_zsl > self.best_accuracy[0]:
            self.best_accuracy[0] = accuracy_zsl
            # `label` is the (possibly -1) position in this expert's candidate
            # columns; `label_class` is always the raw NTU class id.
            label_map = np.full(self.num_classes, -1, dtype=np.int64)
            label_map[eval_classes] = np.arange(len(eval_classes), dtype=np.int64)
            labels_all = label_map[raw_labels]
            self._save_artifacts('zsl', errors, labels_all, accuracy_zsl, nb_iter, indices_all,
                                 label_class=raw_labels)
        if self.competence_active:
            self.logger.info(
                f"Iter {nb_iter}: ZSL Accuracy (competent subset, {int(eligible.sum())}/{len(raw_labels)} samples): {accuracy_zsl:.2f}%"
            )
        else:
            self.logger.info(f"Iter {nb_iter}: ZSL Accuracy: {accuracy_zsl:.2f}% ")
        self.mapping_model.train()

    def test_gzsl(self, nb_iter):
        self.mapping_model.eval()
        total_samples = 0
        correct_predictions = 0
        label_statistics = []
        pred_list = []
        mse_errors = []
        for batch_idx, (gt_motion, label_idx, _, _, _) in enumerate(self.gzsl_loader):
            with torch.no_grad():
                gt_motion = gt_motion.cuda().float() # (bs, 2, 16, 512)
                true_label_array = torch.tensor([self.test_gzsl_label_dict[l.item()] for l in label_idx]).cuda()
                # calculate accuracy -- velocity error
                res_dis = self.mapping_model.predict_gzsl(gt_motion, self.seen_classes, self.unseen_classes, self.attuned_semantics)
                labels = torch.argmax(true_label_array, dim=1)
                predictions = res_dis['predictions_idx']  # (bs, num_noise)
                mse_errors.append(res_dis['mse_error'].detach().float().cpu())
                correct_predictions += (predictions == labels).sum().item()
                label_statistics.append(labels.cpu().numpy())  # 记录标签统计
                pred_list.append(predictions.cpu().numpy())  # (bs, n)
                total_samples += gt_motion.size(0)

        # store statistics
        label_statistics = np.concatenate(label_statistics, axis=0)  # n
        pred_list = np.concatenate(pred_list, axis=0)  # n
        errors = torch.cat(mse_errors, dim=0).numpy()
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
            self._save_artifacts('gzsl', errors, label_statistics, harmonic_mean, nb_iter)
        self.mapping_model.train()

    def _save_artifacts(self, split, errors, labels, accuracy, nb_iter, indices=None, label_class=None):
        """Save trainable expert weights and per-class errors at the best epoch.

        ``errors`` has one row per test sample.  ZSL columns follow
        ``self.unseen_classes``.  GZSL columns follow the raw class ids 0..C-1.
        The frozen Shift-GCN and CLIP weights are intentionally not duplicated.
        """
        trainable_prefixes = (
            'semantic_encoder.', 'motion_encoder.', 'motion_decoder.',
            'semantic_decoder.', 'velocity_predictor.',
        )
        state = {
            k: v.detach().cpu()
            for k, v in self.mapping_model.state_dict().items()
            if k.startswith(trainable_prefixes)
        }
        checkpoint_path = os.path.join(self.args.out_dir, f'best_{split}.pt')
        torch.save({
            'state_dict': state,
            'mask_mode': self.args.mask_mode,
            'task_name': self.args.task_name,
            'iteration': int(nb_iter),
            'accuracy': float(accuracy),
        }, checkpoint_path)

        if split == 'zsl':
            classes = np.asarray(self.eval_unseen_classes, dtype=np.int64)
        else:
            classes = np.arange(self.num_classes, dtype=np.int64)
        scores_path = os.path.join(self.args.out_dir, f'{split}_scores.npz')
        payload = dict(
            error=errors.astype(np.float32),
            label=labels.astype(np.int64),
            classes=classes,
            accuracy=np.float32(accuracy),
            iteration=np.int64(nb_iter),
        )
        if indices is not None:
            payload['index'] = indices.astype(np.int64)
        if label_class is not None:
            payload['label_class'] = label_class.astype(np.int64)
        np.savez_compressed(scores_path, **payload)
        self.logger.info(f"Saved best {split.upper()} checkpoint and scores to {self.args.out_dir}")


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
