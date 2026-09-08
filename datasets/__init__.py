from .base.transforms import *

from utils.misc import get_world_size, get_rank
from torch.utils.data import DataLoader
import hydra
from datasets.base.base_dataset import sample_resolutions, unified_collate_fn
from datasets.base.batched_sampler import DynamicBatchSampler, DynamicDistributedSampler
from dataset_vggt.vggt_base_dataset import Vggt_BaseDataset
from dataset_vggt.hypersim_dataset import HypersimDataset

__HIGH_QUALITY_DATASETS__ = ['ase', 'BlinkVision', 'Game', 'GameNew', 'DynamicStereo', 'FlyingThings3D', 'GTA-sfm', 'Hypersim', 'MatrixCity', 'MidAir', 'Monkaa', 'PointOdyssey', 'Sintel', 'Spring', 'TarTanAir', 'Unreal4k', 'VirtualKitti', 'Habitat', 'MVS_Syn', 'Vkitti']
__MIDDLE_QUALITY_DATASETS__ = ['BlendedMVG', 'BlendedMVS', 'DTU', 'ETH3D', 'ScanNet', 'Scannetpp', 'Taskonomy', 'DL3DV']
__INDOOR_DATASETS__ = ['Hypersim', 'ScanNet', 'Scannetpp', 'Taskonomy', 'ARKitScenes', 'Habitat']

def create_dataloader(cfg, mode):
    '''
    Return a dataloader to manage all sub datasets
    '''

    if mode == 'train' or mode == 'test':
        num_workers = cfg['data'][mode]['num_workers']   #!hjr In distributed training, each process has its own DataLoader, and each dataloader creates 'num_workers' processes to work.
        shuffle = cfg['data'][mode]['shuffle'] #!hjr if shuffle in self-defined sampler
        drop_last = cfg['data'][mode]['drop_last'] #!hjr if drop the last remaining samples in the dataset end
        pin_mem = cfg['data'][mode]['pin_mem']  #!hjr improve data loading performance
        common_config = cfg['data'][mode]['common_config']
        sampler_seed = cfg['data'][mode]['sampler_seed']
        aug_seed = cfg['data'][mode]['aug_seed']
    else:
        raise ValueError('mode must be [train] or [test]')

    
    # pytorch dataset
    if isinstance(cfg['data'][mode]['dataset'], str):
        dataset = eval(cfg['data'][mode]['dataset'])

    world_size = get_world_size()
    rank = get_rank()

    sampler = dataset.make_sampler(common_config, cfg.train.max_img_per_gpu, shuffle=shuffle, world_size=world_size, drop_last=drop_last, seed=sampler_seed)  #!hjr: batch size means total img num per gpu

    # try:
    #     sampler = dataset.make_sampler(common_config, max_img_per_gpu, shuffle=shuffle, drop_last=drop_last)  #!hjr: batch size means total img num per gpu
    # except (AttributeError, NotImplementedError):
    #     #!hjr some origin smapler in Pytorch for exception. Do not use by default
    #     if torch.distributed.is_initialized():
    #         sampler = torch.utils.data.DistributedSampler(
    #             dataset, num_replicas=world_size, rank=rank, shuffle=shuffle, drop_last=drop_last
    #         )
    #     elif shuffle:
    #         sampler = torch.utils.data.RandomSampler(dataset)
    #     else:
    #         sampler = torch.utils.data.SequentialSampler(dataset)

    #!hjr dataloader batch_size default 1
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    return data_loader
