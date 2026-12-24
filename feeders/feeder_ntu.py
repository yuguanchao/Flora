import numpy as np
from torch.utils.data import Dataset
from .part_masks import apply_part_mask_array, validate_mask_mode


class Feeder(Dataset):
    def __init__(self, data_path, unseen_classes, split_type='train', use_features=True, low_shot=True, percentage=0.01, mask_mode='none', allowed_classes=None):
        self.data_path = data_path
        self.unseen_classes = unseen_classes
        self.split_type = split_type
        self.use_features = use_features
        self.low_shot = low_shot
        self.percentage = percentage
        validate_mask_mode(mask_mode)
        if use_features and mask_mode != 'none':
            raise ValueError(
                "mask_mode='{}' needs raw joint coordinates (use_features=False). "
                "The pre-extracted 256-D feature vectors do not contain body-part positions.".format(mask_mode)
            )
        self.mask_mode = mask_mode
        if self.use_features:
            self.load_feature()
        else:
            self.load_data()
        # Position of each sample in the unfiltered split.  This lets the
        # evaluator align a competence-filtered expert with the full expert.
        self.original_index = np.arange(len(self.label), dtype=np.int64)
        # Competence-filtered expert: keep only raw class ids in allowed_classes
        # for both its training set and its eligible ZSL evaluation set.
        if allowed_classes is not None:
            keep = np.isin(self.label, np.asarray(sorted(allowed_classes), dtype=np.int64))
            if not np.any(keep):
                raise ValueError(
                    "No samples left after competence filtering for split '{}', mask '{}'".format(self.split_type, mask_mode)
                )
            original_total = len(self.label)
            self.data = self.data[keep]
            self.label = self.label[keep]
            self.original_index = self.original_index[keep]
            if hasattr(self, 'sample_name'):
                self.sample_name = [name for name, is_keep in zip(self.sample_name, keep) if is_keep]
            print("Competence filter {}: kept {}/{} samples".format(self.split_type, len(self.label), original_total))
        if self.split_type == 'train' and self.low_shot == True:
            self.sample_data()

    def load_data(self):
        # data: N C V T M
        npz_data = np.load(self.data_path)
        if self.split_type == 'train':
            # read all training samples
            self.data = npz_data['x_train']
            self.label = np.where(npz_data['y_train'] > 0)[1]
            # split seen and unseen classes
            unseen_samples_index_list = []
            for label_index, label_ele in enumerate(self.label):
                if label_ele in self.unseen_classes:
                    unseen_samples_index_list.append(label_index)
            self.data = np.delete(self.data, unseen_samples_index_list, axis=0)
            self.label = np.delete(self.label, unseen_samples_index_list, axis=0)
            self.sample_name = ['train_' + str(i) for i in range(len(self.data))]
        elif self.split_type == 'test_zsl':
            # read all training samples
            self.data = npz_data['x_test']
            self.label = np.where(npz_data['y_test'] > 0)[1]
            # ZSL setting - split seen and unseen classes
            unseen_samples_index_list = []
            for label_index, label_ele in enumerate(self.label):
                if label_ele in self.unseen_classes:
                    unseen_samples_index_list.append(label_index)
            self.data = self.data[unseen_samples_index_list]
            self.label = self.label[unseen_samples_index_list]
            self.sample_name = ['test_' + str(i) for i in range(len(self.data))]
        elif self.split_type == 'test_gzsl':
            # read all training samples
            self.data = npz_data['x_test']
            self.label = np.where(npz_data['y_test'] > 0)[1]
            # GZSL setting
            self.data = self.data
            self.label = self.label
            self.sample_name = ['test_' + str(i) for i in range(len(self.data))]
        else:
            raise NotImplementedError('data split only supports train/test')
        N, T, _ = self.data.shape
        self.data = self.data.reshape((N, T, 2, 25, 3)).transpose(0, 4, 1, 3, 2)
        # data: [N, 3, T, 25, 2].  Apply the fixed missing-part mask after
        # normalization/reshaping, so every split sees the same body-part setup.
        self.data = apply_part_mask_array(self.data, self.mask_mode)
    
    def load_feature(self):
        # data: N C V T M
        npz_data = np.load(self.data_path)
        if self.split_type == 'train':
            # read all training samples
            self.data = npz_data['train_data']
            self.label = npz_data['train_label'] 
            self.sample_name = ['train_' + str(i) for i in range(len(self.data))]
        elif self.split_type == 'test_zsl':
            # read all zsl samples
            self.data = npz_data['zsl_data']
            self.label = npz_data['zsl_label']
            self.sample_name = ['test_' + str(i) for i in range(len(self.data))]
        elif self.split_type == 'test_gzsl':
            # read all training samples
            self.data = npz_data['gzsl_data']
            self.label = npz_data['gzsl_label']
            self.sample_name = ['test_' + str(i) for i in range(len(self.data))]
        else:
            raise NotImplementedError('data split only supports train/test')
    
    def sample_data(self):
        sampled_data = []
        sampled_label = []
        sampled_original_index = []
        for cls in np.unique(self.label):
            cls_indices = np.where(self.label == cls)[0]
            sample_size = max(1, int(self.percentage * len(cls_indices)))  
            sampled_indices = np.random.choice(cls_indices, size=sample_size, replace=False)
            sampled_data.append(self.data[sampled_indices])
            sampled_label.append(self.label[sampled_indices])
            sampled_original_index.append(self.original_index[sampled_indices])
        self.data = np.concatenate(sampled_data, axis=0)
        self.label = np.concatenate(sampled_label, axis=0)
        self.original_index = np.concatenate(sampled_original_index, axis=0)
        self.sample_name = ['train_' + str(i) for i in range(len(self.data))]
        print(f"Sampled {len(self.data)} samples for training.")

    def __len__(self):
        return len(self.label)

    def __iter__(self):
        return self

    def __getitem__(self, index):
        data_numpy = self.data[index]
        label = self.label[index]
        data_numpy = np.array(data_numpy)
        # for contrastive samples
        different_label_indices = [i for i in range(len(self.label)) if self.label[i] != label]
        if not different_label_indices:
            same_label_indices = [i for i in range(len(self.label)) if i != index and self.label[i] == label]
            if not same_label_indices:  
                contrast_index = index
            else:
                contrast_index = np.random.choice(same_label_indices)
        else:
            contrast_index = np.random.choice(different_label_indices)
        contrast_data_numpy = self.data[contrast_index]
        contrast_label = self.label[contrast_index]
        contrast_data_numpy = np.array(contrast_data_numpy)
        return data_numpy, label, contrast_data_numpy, contrast_label, int(self.original_index[index])
    
