import torch
import numpy as np
from collections import deque
from torch.utils.data import BatchSampler, Sampler
from torch.distributed import get_world_size

def round_by(total, multiple, up=False):
    if up: #!hjr up round
        total = total + multiple-1
    else: #!hjr down round
        total = total
    return (total//multiple) * multiple



class CustomSampler_Vggt(Sampler):

    """ 
    A base class that for datasets sampling in vggt

    Random sampling under a constraint: each sample in the batch has the same feature, 
    which is chosen randomly from a known pool of 'features' for each batch.

    For instance, the 'feature' could be the image aspect-ratio.

    The index returned is a tuple (sample_idx, feat_idx).
    This sampler ensures that each series of `batch_size` indices has the same `feat_idx`.
    """

    def __init__(self, dataset, max_img_per_gpu, aspect_ratio_range, batch_img_range, recent_buffer_size, world_size=1, drop_last=True, seed=777):
        self.aspect_ratio_range = aspect_ratio_range
        self.len_dataset = N = len(dataset)
        self.total_size = round_by(N, world_size) if drop_last else N  #?hjr: if accelerate handle unsame sample nums on diff processes?
        self.epoch = None

        self.total_img_num = max_img_per_gpu
        self.batch_img_range = batch_img_range
        self.recent_buffer_size = recent_buffer_size
        self.default_seed = seed

    #! hjr global sample nums for accelerate auto shard
    def __len__(self):
        return self.total_size
    
    def set_epoch(self, epoch):
        self.epoch = epoch

    def _mask_recent(self, queue, mask, pos):
        if len(queue) == queue.maxlen:
            popped = queue.popleft()
            mask[popped] = False #! pop pos can be selected again
        queue.append(pos)
        mask[pos] = True #! newly added pos can not be selected

    def __iter__(self):
        if self.epoch is None:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
        else:
            seed = self.epoch + self.default_seed
        rng = np.random.default_rng(seed=seed)


        sample_idxs = np.arange(self.total_size)
        rng.shuffle(sample_idxs)

        # feat_idxs = rng.integers(self.pool_size, size=self.total_size).astype(np.int64) #!hjr fixed types of aspect_ratio
        random_ratios = np.round(rng.uniform(self.aspect_ratio_range[0], self.aspect_ratio_range[1], size=self.total_size), 2) #!hjr random types of aspect_ratio
        batch_size_pools = np.full(self.total_size, self.total_img_num, dtype=np.int64)

        L = self.total_size
        recent_mask = np.zeros(L, dtype=bool)
        recent_queue = deque(maxlen=min(self.recent_buffer_size, L)) #!hjr sliding window management, a buffer to temporaly ignore recent indices.

        for i in range(L):
            length_rng = np.random.default_rng(seed=(i)//get_world_size())
            length = np.floor(self.total_img_num / length_rng.integers(self.batch_img_range[0], self.batch_img_range[1], endpoint=True)).astype(int)  #! actually how many batches per gpu
            length = max(1, length)

            remaining_idx = np.where(~recent_mask)[0]  #! which idx can be selected (outside the recent_queue)

            if remaining_idx.size >= length:
                select_pos = rng.choice(remaining_idx, size=length, replace=False)
            else:
                select_pos = rng.integers(0, L, size=length)

            sub_sample_idxs = sample_idxs[np.atleast_1d(select_pos)].tolist() 

            for p in np.atleast_1d(select_pos):
                self._mask_recent(recent_queue, recent_mask, p)

            yield tuple(sub_sample_idxs + [random_ratios[i//get_world_size()]] + [int(batch_size_pools[i])])


class BatchedRandomSampler(BatchSampler):

    def __init__(self, sampler: CustomSampler_Vggt, batch_size=1, drop_last=True):
        self.batch_size = 1
        self.drop_last = drop_last
        self.sampler = sampler
    
    def set_epoch(self, epoch):
        self.sampler.set_epoch(epoch)


# class BatchedRandomSampler:

#     """ 
#     Random sampling under a constraint: each sample in the batch has the same feature, 
#     which is chosen randomly from a known pool of 'features' for each batch.

#     For instance, the 'feature' could be the image aspect-ratio.

#     The index returned is a tuple (sample_idx, feat_idx).
#     This sampler ensures that each series of `batch_size` indices has the same `feat_idx`.
#     """

#     def __init__(self, dataset, batch_size, pool_size, world_size=1, rank=0, drop_last=True):
#         self.batch_size = batch_size
#         self.pool_size = pool_size

#         self.len_dataset = N = len(dataset)
#         self.total_size = round_by(N, batch_size*world_size) if drop_last else N
#         assert world_size == 1 or drop_last, 'must drop the last batch in distributed mode'

#         # distributed sampler
#         self.world_size = world_size
#         self.rank = rank
#         self.epoch = None

#     def __len__(self):
#         return self.total_size // self.world_size

#     def set_epoch(self, epoch):
#         self.epoch = epoch

#     def __iter__(self):
#         # prepare RNG
#         if self.epoch is None:
#             assert self.world_size == 1 and self.rank == 0, 'use set_epoch() if distributed mode is used'
#             seed = int(torch.empty((), dtype=torch.int64).random_().item())
#         else:
#             seed = self.epoch + 777
#         rng = np.random.default_rng(seed=seed)

#         # random indices (will restart from 0 if not drop_last)
#         sample_idxs = np.arange(self.total_size)
#         rng.shuffle(sample_idxs)

#         # random feat_idxs (same across each batch)
#         n_batches = (self.total_size+self.batch_size-1) // self.batch_size
#         feat_idxs = rng.integers(self.pool_size, size=n_batches)
#         feat_idxs = np.broadcast_to(feat_idxs[:, None], (n_batches, self.batch_size))
#         feat_idxs = feat_idxs.ravel()[:self.total_size]

#         # put them together
#         idxs = np.c_[sample_idxs, feat_idxs]  # shape = (total_size, 2)

#         # Distributed sampler: we select a subset of batches
#         # make sure the slice for each node is aligned with batch_size
#         size_per_proc = self.batch_size * ((self.total_size + self.world_size *
#                                            self.batch_size-1) // (self.world_size * self.batch_size))
#         idxs = idxs[self.rank*size_per_proc: (self.rank+1)*size_per_proc]

#         yield from (tuple(idx) for idx in idxs)