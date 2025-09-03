import numpy as np
import torch
import torchvision.transforms as transforms
import h5py
import cv2
import json
import os
import hydra
import logging
from dataset.mask_preprocessing import PREPROCESSING_FUNCTION_REGISTRY
from .clip_modules.maskclip_onnx.maskclip_onnx import tokenize

log = logging.getLogger(__name__)

class EpisodicDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_path_list, camera_names, norm_stats, episode_ids, episode_len,
                 chunk_size, policy_class, *args, **kwargs):
        super(EpisodicDataset).__init__()
        self.episode_ids = episode_ids
        self.dataset_path_list = dataset_path_list
        self.camera_names = camera_names
        self.norm_stats = norm_stats
        self.episode_len = episode_len
        self.chunk_size = chunk_size
        self.cumulative_len = np.cumsum(self.episode_len)
        self.max_episode_len = max(episode_len)
        self.policy_class = policy_class
        if self.policy_class == 'Diffusion':
            self.augment_images = True
        else:
            self.augment_images = False
        self.transformations = None


    def __len__(self):
        return self.cumulative_len[-1]  # sum(self.episode_len)

    def _locate_transition(self, index):
        assert index < self.cumulative_len[-1]
        episode_index = np.argmax(self.cumulative_len > index)  # argmax returns first True index
        start_ts = index - (self.cumulative_len[episode_index] - self.episode_len[episode_index])
        episode_id = self.episode_ids[episode_index]
        return episode_id, start_ts
    
    def _extract_h5(self,dataset_path, start_ts, compressed=True):
        with h5py.File(dataset_path, 'r') as root:

            action = root["/actions"][()]

            original_action_shape = action.shape
            episode_len = original_action_shape[0]
            qpos = root['/obs/qpos'][start_ts]


            image_dict = dict()
            for cam_i, cam_name in enumerate(self.camera_names):
                if compressed:
                    compressed_len = root[f"/compress_len/{cam_name}"]
                    length = int(compressed_len[start_ts])
                    image_dict[cam_name] = root[f'/obs/{cam_name}'][start_ts][:length]

                else:
                    image_dict[cam_name] = root[f'/obs/{cam_name}'][start_ts]

            action = action[start_ts:]
            action_len = episode_len - start_ts


        padded_action = np.zeros((self.max_episode_len, original_action_shape[1]), dtype=np.float32)
        padded_action[:action_len] = action
        is_pad = np.zeros(self.max_episode_len)
        is_pad[action_len:] = 1

        padded_action = padded_action[:self.chunk_size]
        is_pad = is_pad[:self.chunk_size]
        
        raw_data = dict(
            image_dict=image_dict,
            qpos=qpos,
            action=padded_action,
            is_pad=is_pad
        )

        return raw_data
    
    def _decompress(self,raw_data):
        image_dict = raw_data["image_dict"]
        for cam_name in image_dict.keys():
            if "depth" in cam_name:
                decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_ANYDEPTH)
            else:
                decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_COLOR)

            image_dict[cam_name] = np.array(decompressed_image)  
        return image_dict
    
    def _image_postprocess(self,datas, image_dict):
        all_cam_images = []
        
        for cam_name in self.camera_names:
            all_cam_images.append(image_dict[cam_name])

        all_cam_images = np.stack(all_cam_images, axis=0)

        # construct observations
        image_data = torch.from_numpy(all_cam_images).float()
        image_data = torch.einsum('k h w c -> k c h w', image_data)
        # normalize image and change dtype to float
        image_data = image_data / 255.0

        datas.update(dict(
            image=image_data
        ))

        return datas
    
    def _extra_postprocess(self, datas, raw_data):
        return datas
    
    def _qpos_postprocess(self, datas:dict, raw_data):
        qpos = raw_data['qpos']
        padded_action = raw_data['action']
        is_pad = raw_data['is_pad']

        qpos_data = torch.from_numpy(qpos).float()
        action_data = torch.from_numpy(padded_action).float()
        is_pad = torch.from_numpy(is_pad).bool()

        
        if 'DP' in self.policy_class:
            # normalize to [-1, 1]
            action_data = ((action_data - self.norm_stats["action_min"]) / (
                    self.norm_stats["action_max"] - self.norm_stats["action_min"])) * 2 - 1
        else:
            # normalize to mean 0 std 1
            action_data = (action_data - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]

        qpos_data = (qpos_data - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]

        datas.update(dict(
            qpos=qpos_data,
            action=action_data,
            is_pad=is_pad
        ))

        return datas



    def __getitem__(self, index):
        episode_id, start_ts = self._locate_transition(index)
        dataset_path = self.dataset_path_list[episode_id]

        compressed = True 

        raw_data = self._extract_h5(dataset_path, start_ts)

        if compressed:
            raw_data["image_dict"] = self._decompress(raw_data)


        datas = dict()

        self._qpos_postprocess(datas, raw_data)
        datas = self._image_postprocess(datas, raw_data["image_dict"])
        datas=  self._extra_postprocess(datas, raw_data)

        return datas


class EpisodicDatasetMask(EpisodicDataset):
    def __init__(self,mask_process="one_object",  *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mask_preprocessing_name = mask_process
        log.info("Use Mask Preprocessing: " + self._mask_preprocessing_name)
    def _decompress(self, raw_data):
        image_dict = raw_data["image_dict"]
        for cam_name in image_dict.keys():
            if "depth" in cam_name:
                decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_ANYDEPTH)
            elif "seg" in cam_name:
                decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_UNCHANGED)
                decompressed_image = PREPROCESSING_FUNCTION_REGISTRY[self._mask_preprocessing_name](decompressed_image,gripper=False)
            else:
                decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_COLOR)

            image_dict[cam_name] = np.array(decompressed_image)  
        return image_dict

class EpisodicDatasetMaskTarget(EpisodicDatasetMask):
    def __init__(self,mask_process="one_object",  *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mask_preprocessing_name = mask_process
        log.info("Use Mask Preprocessing: " + self._mask_preprocessing_name)

    def _extract_h5(self,dataset_path, start_ts, compressed=True):
        with h5py.File(dataset_path, 'r') as root:

            action = root["/actions"][()]

            original_action_shape = action.shape
            episode_len = original_action_shape[0]
            qpos = root['/obs/qpos'][start_ts]

            start_ts_init = np.random.randint(0, start_ts) if start_ts > 0 else 0

            qpos_init = root['/obs/qpos'][start_ts_init]
            image_dict = dict()
            for cam_i, cam_name in enumerate(self.camera_names):
                if "target" in cam_name:
                    continue
                if compressed:
                    compressed_len = root[f"/compress_len/{cam_name}"]
                    length = int(compressed_len[start_ts])
                    image_dict[cam_name] = root[f'/obs/{cam_name}'][start_ts][:length]
                else:
                    image_dict[cam_name] = root[f'/obs/{cam_name}'][start_ts]
                if cam_name == "cam_high_seg":
                    
                    image_dict[cam_name+"_target"] = root[f'/obs/{cam_name}'][start_ts_init][:int(compressed_len[start_ts_init])]


            action = action[start_ts:]
            action_len = episode_len - start_ts


        padded_action = np.zeros((self.max_episode_len, original_action_shape[1]), dtype=np.float32)
        padded_action[:action_len] = action
        is_pad = np.zeros(self.max_episode_len)
        is_pad[action_len:] = 1

        padded_action = padded_action[:self.chunk_size]
        is_pad = is_pad[:self.chunk_size]
        
        return dict(
            image_dict=image_dict,
            qpos=qpos,
            qpos_init=qpos_init,
            action=padded_action,
            is_pad=is_pad
        )
    
    def _qpos_postprocess(self, datas, raw_data):
        datas = super()._qpos_postprocess(datas, raw_data)

        qpos_init_data = torch.from_numpy(raw_data['qpos_init']).float()

        qpos_init_data = (qpos_init_data - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]

        datas.update(dict(
            qpos_init=qpos_init_data
        ))

        return datas


class EpisodicDatasetTask(EpisodicDatasetMask):
    def __init__(self, clip_generator, task_id = 0,  *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.clip_generator = hydra.utils.instantiate(clip_generator)

        self.skill_list = []
        self.task_count = 0
        self.latent_goal_list = []
        self._prepare_skills(self.dataset_path_list)
        # log.info(f"Learning Skill: {skill}")
    def _prepare_skills(self, dataset_path_list):
        for dataset_path in dataset_path_list:
            with h5py.File(dataset_path, 'r') as root:
                skill_names = root.attrs["skill_names"]
                for skill_name in skill_names:
                    if skill_name not in self.skill_list:
                        self.skill_list.append(skill_name)
                        self.task_count += 1
                        clip_features = self.clip_generator.get_text_token([skill_name])[0].cpu()
                        self.latent_goal_list.append(clip_features)
        log.info(f"Total skills: {self.skill_list}")
        
    def _decompress(self, raw_data):
        image_dict = raw_data["image_dict"]
        mask_preprocessing_name = self._mask_preprocessing_name
        for cam_name in image_dict.keys():
            if "seg" in cam_name:
                decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_UNCHANGED)
                decompressed_image = PREPROCESSING_FUNCTION_REGISTRY[mask_preprocessing_name](decompressed_image,gripper=False)
            else:
                raise NotImplementedError(f"Camera {cam_name} not supported for decompression in EpisodicDatasetTaskDual")
                # decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_COLOR)

            image_dict[cam_name] = np.array(decompressed_image)  
        return image_dict

    def _extra_postprocess(self, datas, raw_data):
        #skill_token = raw_data['current_skill'][0].unsqueeze(0)  # (77,)
        skill_name = raw_data['skill_name'][0]

        task_id = self.skill_list.index(skill_name)
        clip_features = self.latent_goal_list[task_id]  # (77,)
        
        datas.update(dict(
            #current_skill=skill_token, 
            lang_text=skill_name,
            task_idx=task_id,
            latent_goal=clip_features) # A,77
        )
        return datas
        
    
    def _extract_h5(self,dataset_path, start_ts, compressed=True):
        with h5py.File(dataset_path, 'r') as root:

            action = root["/actions"][()]

            skill_names = root.attrs["skill_names"]  ## 这句报错了

            original_action_shape = action.shape
            episode_len = original_action_shape[0]
            qpos = root['/obs/qpos'][start_ts]

            image_dict = dict()
            cam_name = "cam_high_seg"
            compressed_len = root[f"/compress_len/{cam_name}"]
            length = int(compressed_len[start_ts])
            image_dict[cam_name] = root[f'/obs/{cam_name}'][start_ts][:length]

            #current_skill = tokenize([skill_names[int(_)] for _ in root["/skill"][start_ts]]) # TODO: dual skills (2,) -> (2,77)
            current_skill_names = [skill_names[int(_)] for _ in root["/skill"][start_ts]]
            action = action[start_ts:]
            action_len = episode_len - start_ts


        padded_action = np.zeros((self.max_episode_len, original_action_shape[1]), dtype=np.float32)
        padded_action[:action_len] = action
        is_pad = np.zeros(self.max_episode_len)
        is_pad[action_len:] = 1

        padded_action = padded_action[:self.chunk_size]
        is_pad = is_pad[:self.chunk_size]
        
        return dict(
            image_dict=image_dict,
            qpos=qpos,
            action=padded_action,
            is_pad=is_pad,
            #current_skill=current_skill,
            skill_name=current_skill_names # for debug
        )
        
    def __getitem__(self, index):
        raw_data = super().__getitem__(index)
        # 方便debug以及训练的info
        raw_data['idx'] = index
        return raw_data




class EpisodicDatasetMaskSparse(EpisodicDatasetMask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
    def _decompress(self, image_dict):
        for cam_name in image_dict.keys():
            if "depth" in cam_name:
                decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_ANYDEPTH)
            elif "seg" in cam_name:
                decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_UNCHANGED)
                input_coords_list,input_feats_list = PREPROCESSING_FUNCTION_REGISTRY[self._mask_preprocessing_name](decompressed_image)
                break
            else:
                decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_COLOR)

        return input_coords_list, input_feats_list

    def _image_postprocess(self, datas, image_datas):
        input_coords_list, input_feats_list = image_datas
        datas.update(dict(
            input_coords_list=input_coords_list,
            input_feats_list=input_feats_list
        ))

        return datas


class EpisodicDatasetMaskSparseClip(EpisodicDatasetMaskSparse):
    def __init__(self, clip_generator,targets_map,  *args, **kwargs):
        super().__init__(*args, **kwargs)

        clip_generator = hydra.utils.instantiate(clip_generator)

        self._clip_features = dict()
        targets = list(targets_map.keys())
        self._targets_map = targets_map # name: segid in sim
        clip_features = clip_generator.get_text_token(targets).cpu()
        for i, key in enumerate(targets):
            self._clip_features[key] = clip_features[i]
        
        del clip_generator

        log.info(f"Use targets: {targets}")
        
    def _decompress(self, image_dict):
        for cam_name in image_dict.keys():
            if "depth" in cam_name:
                decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_ANYDEPTH)
            elif "seg" in cam_name:
                decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_UNCHANGED)
                input_coords_list,input_feats_list = PREPROCESSING_FUNCTION_REGISTRY\
                [self._mask_preprocessing_name](decompressed_image,self._clip_features, self._targets_map)

                break
            else:
                decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_COLOR)

        return input_coords_list, input_feats_list

    def _image_postprocess(self, datas, image_datas):
        input_coords_list, input_feats_list = image_datas
        datas.update(dict(
            input_coords_list=input_coords_list,
            input_feats_list=input_feats_list
        ))

        return datas


class EpisodicDatasetTaskDual(EpisodicDatasetTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._prepare_objects(kwargs["dataset_path_list"])
    def _check_name_in(self,src,target):
        flag = False
        for name in src:
            if name in target:
                flag = True
                break
        return flag
    def _prepare_objects(self, dataset_path_list):
        self._object_clip_features = dict()
        self._object_segid_invmap = dict()

        old_word_map = {
            "trans_beaker":"transparent beaker",
            "small_plate":"small plate",
            "red injector":"injector",
        }

        for dataset_path in dataset_path_list:
            with h5py.File(dataset_path, 'r') as root:
                object_list = json.loads(root.attrs["mask_object_list"])
                # just for 0704 shake collection fault
                if "shake_flask_0704" in dataset_path:
                    object_list = ["transparent flask"]    
                seg_names = json.loads(root.attrs["seg_names"])
                for object_name in object_list:

                    object_name_nature = old_word_map[object_name] if object_name in old_word_map.keys() else object_name

                    if object_name not in self._object_clip_features.keys():
                        # self.task_count += 1
                        clip_features = self.clip_generator.get_text_token([object_name_nature])[0].cpu()
                        self._object_clip_features[object_name] = clip_features
                        log.info(f"[CLIP] Object {object_name} has been added to the object clip features using {object_name_nature}.")
                    for segid, object_name_seg in seg_names.items():
                        object_names = object_name.split(" ")
                        if self._check_name_in(object_names, object_name_seg):
                            if object_name not in self._object_segid_invmap.keys():
                                self._object_segid_invmap[object_name] = dict()
                            self._object_segid_invmap[object_name][dataset_path] = int(segid)
                            break
        log.info(f"Total objects: {self._object_clip_features.keys()}")

    def _decompress(self, raw_data):
        image_dict = raw_data["image_dict"]
        return image_dict
    def _image_postprocess(self, datas, image_datas):
        return datas
    def _extra_postprocess(self, datas, raw_data):
        #datas = super()._extra_postprocess(datas, raw_data)
        left_skill_name = raw_data['skill_name'][0]
        right_skill_name = raw_data['skill_name'][1]

        left_task_id = self.skill_list.index(left_skill_name)
        right_task_id = self.skill_list.index(right_skill_name)
        left_clip_features = self.latent_goal_list[left_task_id] # 512
        right_clip_features = self.latent_goal_list[right_task_id] # 512

        # print(f"Left task: {left_task_id}, Right task: {right_task_id}")
        
        datas.update(dict( 
            lang_text=[left_skill_name, right_skill_name],
            task_idx=[left_task_id, right_task_id],
            left_latent_goal=left_clip_features,
            right_latent_goal=right_clip_features
        )
        )
        
        for side in ["left", "right"]:
            input_coords_list, input_feats_list = raw_data[side]
            datas[side] = dict(
                input_coords_list=input_coords_list,
                input_feats_list=input_feats_list
            )
            
        return datas
        
    
    def _extract_h5(self,dataset_path, start_ts, compressed=True):
        datas = super()._extract_h5(dataset_path, start_ts, compressed)
        with h5py.File(dataset_path, 'r') as root:
            mp_names = list(root.attrs["mask_process_map"]) 

            object_names = np.asarray(json.loads(root.attrs["mask_object_list"]))

            masks = root["masks"][start_ts].astype(np.int_) # 2,3

            if "shake_flask_0704" in dataset_path:
                object_names = np.asarray(["transparent flask"])
                if masks[0,1] > 0:
                    masks[0,0] = 1
                    masks = masks.astype(np.int_)

        seg = cv2.imdecode(datas["image_dict"]["cam_high_seg"], cv2.IMREAD_UNCHANGED)

        sides = ["left", "right"]
        image_new_datas = dict()
        for idx,obj_mask in enumerate(masks):
            obj_names = object_names[obj_mask[:-1]>0.5]
            if len(obj_names) == 0:
                image_new_datas[sides[idx]] = [
                    [np.zeros((0, 2), dtype=np.int32)],  # coords
                    [np.zeros((0, 512), dtype=np.float32)]  # feats
                ]
                continue
            seg_processing = mp_names[int(obj_mask[-1])-1]
            # if "norm" in seg_processing:
            coords_mask_list = []
            feats_mask_list = []

            for object_name in obj_names:
                segid = self._object_segid_invmap[object_name][dataset_path]

                coords = np.stack(np.where(seg==segid),axis=-1).astype(np.int32)
                N = coords.shape[0]
                coords_mask_list.append(coords)
                feats = self._object_clip_features[object_name].unsqueeze(0).repeat(N,1).float().numpy()
                feats_mask_list.append(feats)

            input_coords_list = [np.concatenate(coords_mask_list,axis=0)]
            input_feats_list = [np.concatenate(feats_mask_list,axis=0)]
            # else:
            #     input_coords_list, input_feats_list = PREPROCESSING_FUNCTION_REGISTRY
            #     [self._mask_preprocessing_name](seg, self._object_clip_features)
            image_new_datas[sides[idx]] = [input_coords_list, input_feats_list]

        datas.update(image_new_datas)
        return datas





def fastinv(E):
    E_new = np.eye(4)
    E_new[:3, :3] = E[:3, :3].T
    E_new[:3, 3] = -E[:3, :3].T @ E[:3, 3]
    return E_new

class EpisodicDatasetMaskCamera(EpisodicDatasetMask):
    def _extract_h5(self, dataset_path, start_ts, compressed=True):
        results = super()._extract_h5(dataset_path, start_ts, compressed)
        K = np.array([
            [745.779/2, 0,       628.284/2],
            [0,       745.327/2, 364.438/2],
            [0,       0,       1]
        ])
        with h5py.File(dataset_path, 'r') as root:
            E = np.asarray(root.attrs["cam_pose"]).reshape(3,4)
            E = fastinv(E) # 1,4,4
        results["Ks"] = K[None]
        results["c2ws"] = E[None]
        return results
    def _extra_postprocess(self, datas, raw_data):
        Ks = torch.from_numpy(raw_data["Ks"]).float()
        c2ws = torch.from_numpy(raw_data["c2ws"]).float()
        datas.update(dict(
            Ks = Ks,
            c2ws = c2ws
        ))
        return datas
    







class EpisodicDatasetBBox(EpisodicDataset):
    def __init__(self, mask_ids,  *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mask_ids = mask_ids
        log.info("Use Mask IDs: ", self._mask_ids)

    def _image_postprocess(self, datas, image_datas):
        bboxes = image_datas

        datas.update(dict(
            image=torch.from_numpy(bboxes).float()
        ))

        return datas
    def _decompress(self, image_dict):
        
        for cam_name in image_dict.keys():
            if "depth" in cam_name:
                decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_ANYDEPTH)
            elif "seg" in cam_name:
                decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_UNCHANGED)
                mask_ids = self._mask_ids

                bboxes = np.zeros(4*len(mask_ids), dtype=np.float32) # x_min, y_min, x_max, y_max
                h,w = decompressed_image.shape[:2]
                for i, mask_id in enumerate(mask_ids):
                    
                    mask = decompressed_image==mask_id

                    nonzero_indices = np.argwhere(mask)

                    # Compute the bounding box
                    if len(nonzero_indices) > 0:
                        y_min, x_min = nonzero_indices.min(axis=0)
                        y_max, x_max = nonzero_indices.max(axis=0)
                        bboxes[4*i:4*(i+1)] = [x_min/w,y_min/h,x_max/w,y_max/h]
            else:
                decompressed_image = cv2.imdecode(image_dict[cam_name], cv2.IMREAD_COLOR)
            
        return bboxes
            

            
            


class EpisodicDataset3D(EpisodicDataset):
    def __init__(self, voxel_size, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.voxel_size = voxel_size
        # self._aloha_meshes = hydra.utils.instantiate(kwargs.get("aloha_meshes", None))
        # log.info(f"Use Aloha Meshes: {self._aloha_meshes}")
        # if self._aloha_meshes is not None:
        #     self._aloha_meshes.eval()
        #     self._aloha_meshes.to("cpu")
        

    def __len__(self):
        return self.cumulative_len[-1]  # sum(self.episode_len)

    def _locate_transition(self, index):
        assert index < self.cumulative_len[-1]
        episode_index = np.argmax(self.cumulative_len > index)  # argmax returns first True index
        start_ts = index - (self.cumulative_len[episode_index] - self.episode_len[episode_index])
        episode_id = self.episode_ids[episode_index]
        return episode_id, start_ts

    def __getitem__(self, index):
        episode_id, start_ts = self._locate_transition(index)
        # start_ts=0
        dataset_path = self.dataset_path_list[episode_id]
        try:
            # log.info(dataset_path)
            with h5py.File(dataset_path, 'r') as root:

                K = np.asanyarray(json.loads(root.attrs["K"])).reshape(3,3)

                try:  # some legacy data does not have this attribute
                    is_sim = root.attrs['sim']
                except:
                    is_sim = False
                compressed = True  # root.attrs.get('compress', False)

                action = root["/actions"][()]

                original_action_shape = action.shape
                episode_len = original_action_shape[0]

                cam_name = "cam_high_depth"

                image_dict = dict()

                compressed_len = root[f"/compress_len/{cam_name}"]
                length = int(compressed_len[start_ts])
                image_dict[cam_name] = root[f'/obs/{cam_name}'][start_ts][:length]

                image_dict[cam_name] = cv2.imdecode(image_dict[cam_name],cv2.IMREAD_ANYDEPTH)

                

                depth = image_dict["cam_high_depth"]


                fx = K[0, 0]
                fy = K[1, 1]
                cx = K[0, 2]
                cy = K[1, 2]

                z =  depth/ 1000.
                
                H, W = z.shape
                xi, yi = np.meshgrid(np.arange(W), np.arange(H))
                x = (xi - cx) / fx * z
                y = (yi - cy) / fy * z
                pcs = np.stack([x, y, z], axis=-1)

                qpos = root['/obs/qpos'][start_ts]

                WHOLE = False

                if not WHOLE:


                    cam_name = "cam_high_seg"

                    compressed_len = root[f"/compress_len/{cam_name}"]
                    length = int(compressed_len[start_ts])
                    image_dict[cam_name] = root[f'/obs/{cam_name}'][start_ts][:length]

                    image_dict[cam_name] = cv2.imdecode(image_dict[cam_name],cv2.IMREAD_UNCHANGED)

                    seg = image_dict["cam_high_seg"]

                    mask_id = [39] # 39,40


                    # mask = (z < 0.9) #& (y > -0.15)
                    pcs = np.concatenate([pcs[seg==id, :3] for id in mask_id],axis=0)


                    

                    # qpos_copy = qpos.copy()
                    # qpos_copy[6] = qpos_copy[6] * (0.041-0.0084) + 0.0084

                    # aloha_pc = self._aloha_meshes.forward_kinematics(torch.from_numpy(qpos_copy[:7])[None])[0].numpy()
                    # if len(aloha_pc) > 0:
                    #     pcs = np.concatenate([aloha_pc,pcs],axis=0)
                    np.random.shuffle(pcs)
                else:
                    mask = (z < 0.9) 
                    pcs = pcs[mask, :3]
                    
                
                

                action = action[start_ts:]
                action_len = episode_len - start_ts
            
            # paths = list(os.path.split(dataset_path))
            # paths[-2] += "_3d" 
            # with h5py.File(os.path.join(*tuple(paths)), 'r') as root:
            #     pcs = root["ptsob"][start_ts].astype(np.float32) # 2,512,3


            # self.is_sim = is_sim
            padded_action = np.zeros((self.max_episode_len, original_action_shape[1]), dtype=np.float32)
            padded_action[:action_len] = action

            padded_action = padded_action[:self.chunk_size]

            qpos_data = torch.from_numpy(qpos)
            action_data = torch.from_numpy(padded_action)

            action_data = (action_data - self.norm_stats["action_mean"]) / self.norm_stats["action_std"] #* (1.-np.isclose(self.norm_stats["action_std"],0, atol=1e-3))
            
            qpos_data = (qpos_data - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"] #* (1.-np.isclose(self.norm_stats["qpos_std"],0.,atol=1e-3))


        except Exception as e:
            import traceback
            log.info(e)
            traceback.log.info_exc()
            log.info(f'Error loading {dataset_path} in __getitem__')
            quit()
        input_coords_list = []
        input_feats_list = []
        
            
        coords = np.ascontiguousarray(pcs[:, :3] / self.voxel_size, dtype = np.int32)

        input_coords_list.append(coords)
        input_feats_list.append(pcs.astype(np.float32))

        # log.info(image_data.dtype, qpos_data.dtype, action_data.dtype, is_pad.dtype)
        is_pad = np.zeros(self.max_episode_len)
        is_pad[action_len:] = 1

        is_pad = is_pad[:self.chunk_size]
        is_pad = torch.from_numpy(is_pad).bool()

        return {
            "input_coords_list":input_coords_list,
            'input_feats_list':input_feats_list,
            'qpos':qpos_data.float(),
            'action':action_data.float(),
            "is_pad": is_pad
            }
    




def collate_fn(batch):
    import collections.abc as container_abcs
    import MinkowskiEngine as ME
    if type(batch[0]).__module__ == 'numpy':
        if isinstance(batch[0], np.ndarray):
            return torch.stack([torch.from_numpy(b) for b in batch], 0)
        else:
            return torch.from_numpy(np.asarray(batch))
    elif torch.is_tensor(batch[0]):
        return torch.stack(batch, 0)
    elif isinstance(batch[0], container_abcs.Mapping):
        ret_dict = {}
        for key in batch[0]:
            ret_dict[key] = collate_fn([d[key] for d in batch])
        if 'input_coords_list' in ret_dict.keys():
            coords_batch = ret_dict['input_coords_list']
            feats_batch = ret_dict['input_feats_list']
            coords_batch, feats_batch = ME.utils.sparse_collate(coords_batch, feats_batch)
            ret_dict['input_coords_list'] = coords_batch
            ret_dict['input_feats_list'] = feats_batch

        return ret_dict
    elif isinstance(batch[0], container_abcs.Sequence):
        return [sample for b in batch for sample in b]
    elif isinstance(batch[0], int):
        return torch.tensor([b for b in batch])

    
    raise TypeError("batch must contain tensors, dicts or lists; found {}".format(type(batch[0])))

