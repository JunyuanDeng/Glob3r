import numpy as np
import torch
from .batched_sampler import CustomSampler_Vggt, BatchedRandomSampler


class EasyDataset:

    """ 
    A base class that for sub datasets manipulation
    
    Examples:
    ---------
        2 * dataset ==> repeat each element 2x

        10 @ dataset ==> set the size to 10 (random sampling, duplicates if necessary)

        dataset1 + dataset2 ==> concatenate datasets
    """

    def __add__(self, other):
        return CatDataset_Vggt([self, other])

    def __rmul__(self, factor):
        return MulDataset(factor, self)

    def __rmatmul__(self, factor):
        return ResizedDataset(factor, self)

    def set_epoch(self, epoch):
        pass  # nothing to do by default

    def make_sampler(self, common_config, max_img_per_gpu, shuffle=True, world_size=1, drop_last=True, seed=777):
        aspect_ratio_range = common_config.augs.aspects
        batch_img_range = common_config.img_nums
        recent_buffer_size = common_config.recent_buffer_size
        if not (shuffle):
            raise NotImplementedError('Not implement sequential sampler yet ! ! !')
        sampler = CustomSampler_Vggt(self, max_img_per_gpu, aspect_ratio_range, batch_img_range, recent_buffer_size, world_size=world_size, drop_last=drop_last, seed=seed)
        return BatchedRandomSampler(sampler, batch_size=1, drop_last=drop_last)

class MulDataset (EasyDataset):

    """ 
    Artifically repeat the size of a dataset.
    """

    multiplicator: int

    def __init__(self, multiplicator, dataset):
        assert isinstance(multiplicator, int) and multiplicator > 0
        self.multiplicator = multiplicator
        self.dataset = dataset

    def __len__(self):
        return self.multiplicator * len(self.dataset)

    def __repr__(self):  #!hjr: return configuration information of the dataset
        return f'{self.multiplicator}*{repr(self.dataset)}'

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            idx, other = idx
            return self.dataset[idx // self.multiplicator, other]
        else:
            return self.dataset[idx // self.multiplicator]

    @property
    def _resolutions(self):
        return self.dataset._resolutions


class ResizedDataset (EasyDataset):
    
    """ 
    Artifically changing the size of a dataset.
    """

    new_size: int

    def __init__(self, new_size, dataset):
        assert isinstance(new_size, int) and new_size > 0
        self.new_size = new_size
        self.dataset = dataset

    def __len__(self):
        return self.new_size

    def __repr__(self): #!hjr report the new size in a format of e.g. 10_000
        size_str = str(self.new_size)
        for i in range((len(size_str)-1) // 3):
            sep = -4*i-3
            size_str = size_str[:sep] + '_' + size_str[sep:]
        return f'{size_str} @ {repr(self.dataset)}'

    def set_epoch(self, epoch):
        # this random shuffle only depends on the epoch
        rng = np.random.default_rng(seed=epoch + 999)

        # shuffle all indices
        perm = rng.permutation(len(self.dataset))

        # rotary extension until target size is met
        shuffled_idxs = np.concatenate([perm] * (1 + (len(self)-1) // len(self.dataset)))
        self._idxs_mapping = shuffled_idxs[:self.new_size]

        assert len(self._idxs_mapping) == self.new_size

    def __getitem__(self, idx):
        assert hasattr(self, '_idxs_mapping'), 'You need to call dataset.set_epoch() to use ResizedDataset.__getitem__()'
        if isinstance(idx, tuple):
            *inter_start_index, other, batch_img_num = idx
            data_samples = []
            seq_num = batch_img_num // len(inter_start_index)
            try:
                for sample_index in inter_start_index:
                    new_idx = (self._idxs_mapping[sample_index], other, seq_num) #!hjr: Mapping from new size idx to the original size idx
                    data_samples.append(self.dataset[new_idx])
                self.last_idx = idx
                return data_samples
            except Exception as e:
                print(f"Error getting sub-dataset {self.dataset.dataset_label} at inter-index {idx}: {e}")
                # 使用默认索引作为fallback
                if hasattr(self, 'last_idx') and self.last_idx is not None and self.last_idx != idx:
                    print(f"Reuse the last inter-index: {self.last_idx}")
                    last_idx_list = list(self.last_idx)
                    last_idx_list[-1] = batch_img_num
                    self.last_idx = tuple(last_idx_list)
                    return self.__getitem__(self.last_idx)
        else:
            return self.dataset[self._idxs_mapping[idx]]

    @property
    def _resolutions(self):
        return self.dataset._resolutions


class CatDataset_Vggt (EasyDataset):

    """ 
    Artifically connect multi datasets.
    """

    def __init__(self, datasets):
        for dataset in datasets:
            assert isinstance(dataset, EasyDataset)
        self.datasets = datasets
        self._cum_sizes = np.cumsum([len(dataset) for dataset in datasets])
        self.last_idx = None #! for avoiding failure cases in dataloader

    def __len__(self):
        return self._cum_sizes[-1]

    def __repr__(self):
        # remove uselessly long transform
        return ' + '.join(repr(dataset).replace(',transform=Compose( ToTensor() Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)))', '') for dataset in self.datasets)

    def set_epoch(self, epoch):
        for dataset in self.datasets:
            dataset.set_epoch(epoch)

    def __getitem__(self, idx_tuple):
        other = None
        if isinstance(idx_tuple, tuple):
            *start_idxes, other, total_img_num = idx_tuple #! hjr a, *b, c = [1, 2, 3, 4, 5]   a = 1, b = [2, 3, 4], c = 5
        else:
            raise ValueError("Expected a tuple of indices")
        
        data_samples = []
        seq_num = total_img_num // len(start_idxes)
        try:
            for start_idx in start_idxes:
                db_idx = np.searchsorted(self._cum_sizes, start_idx, 'right')
                dataset = self.datasets[db_idx]
                new_idx = start_idx - (self._cum_sizes[db_idx - 1] if db_idx > 0 else 0)
                if other is not None:
                    new_idx = (new_idx, other, seq_num)
                    data_samples.extend(dataset[new_idx])
            self.last_idx = idx_tuple #! record the last index for robustness
            return data_samples
        except Exception as e:
            print(f"Error getting dataset at index {idx_tuple}: {e}")
            if hasattr(self, 'last_idx') and self.last_idx is not None and self.last_idx != idx_tuple:
                print(f"Reuse the last index: {self.last_idx}")
                return self.__getitem__(self.last_idx)

    @property
    def _resolutions(self):
        resolutions = self.datasets[0]._resolutions
        for dataset in self.datasets[1:]:
            assert tuple(dataset._resolutions) == tuple(resolutions)
        return resolutions



class CatDataset (EasyDataset):
    """ Concatenation of several datasets 
    """

    def __init__(self, datasets):
        for dataset in datasets:
            assert isinstance(dataset, EasyDataset)
        self.datasets = datasets
        self._cum_sizes = np.cumsum([len(dataset) for dataset in datasets])

    def __len__(self):
        return self._cum_sizes[-1]

    def __repr__(self):
        # remove uselessly long transform
        return ' + '.join(repr(dataset).replace(',transform=Compose( ToTensor() Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)))', '') for dataset in self.datasets)

    def set_epoch(self, epoch):
        for dataset in self.datasets:
            dataset.set_epoch(epoch)

    def __getitem__(self, idx):
        other = None
        if isinstance(idx, tuple):
            idx, other = idx

        if not (0 <= idx < len(self)):
            raise IndexError()

        db_idx = np.searchsorted(self._cum_sizes, idx, 'right')
        dataset = self.datasets[db_idx]
        new_idx = idx - (self._cum_sizes[db_idx - 1] if db_idx > 0 else 0)

        if other is not None:
            new_idx = (new_idx, other)
        return dataset[new_idx]

    @property
    def _resolutions(self):
        resolutions = self.datasets[0]._resolutions
        for dataset in self.datasets[1:]:
            assert tuple(dataset._resolutions) == tuple(resolutions)
        return resolutions