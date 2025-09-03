import h5py
import cv2
import os
import numpy as np

class H5Convert:
    def __init__(self):
        pass

    def open_and_save(self,src,dst,fn):
        """
        fn must take root:h5py.File as input
        """
        import shutil
        shutil.copy(src,dst)
        with h5py.File(dst,'r+') as root:
            fn(root)


class InferH5File:
    def __init__(self,dict_items,camera_names,out_dir):
        self.camera_names = camera_names
        self._dict_items = dict_items + camera_names
        self.out_dir = out_dir
    def reset(self):

        data_dict = {
            "/actions":[],
        }
        for name in self._dict_items:
            data_dict["/obs/"+name] = []

        self.data_dict = data_dict
    
    def update_obs(self,action,obs):
        data = self.data_dict
        for name in self._dict_items:
            if name in self.camera_names:
                data["/obs/"+name].append(obs["image"][name])
            else:
                data["/obs/"+name].append(obs[name])
        
        data["/actions"].append(action)

    def get_auto_index(self, dataset_dir, data_suffix='hdf5'):
        max_idx = 99999
        if not os.path.isdir(dataset_dir):
            os.makedirs(dataset_dir)
        for i in range(max_idx + 1):
            if not os.path.isfile(os.path.join(dataset_dir, f'episode_{i:05d}.{data_suffix}')):
                return i
        raise Exception(f"Error getting auto index, or more than {max_idx} episodes")

    def save(self):
        data_dict = self.data_dict

        length = len(data_dict["/actions"])

        print(f"length:{length}")

        out_dir = self.out_dir

        encode_length_max = {}
        encode_length = {}

        for camera_name in self.camera_names:
            encode_length_max[camera_name] = 0
            encode_length[camera_name] = []
            for im_i in range(len(data_dict[f"/obs/{camera_name}"])):
                image = data_dict[f"/obs/{camera_name}"][im_i]
                if "depth" in camera_name or "seg" in camera_name:
                    result, compressed_image = cv2.imencode('.png', image)
                else:
                    result, compressed_image = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 50])
                encode_length[camera_name].append(len(compressed_image))
                if len(compressed_image) > encode_length_max[camera_name]:
                    encode_length_max[camera_name] = len(compressed_image)
                data_dict[f"/obs/{camera_name}"][im_i] = compressed_image
            padded_compressed_image_list = []
            for compressed_image in data_dict[f"/obs/{camera_name}"]:
                padded_compressed_image = np.zeros(encode_length_max[camera_name], dtype='uint8')
                image_len = len(compressed_image)
                padded_compressed_image[:image_len] = compressed_image
                padded_compressed_image_list.append(padded_compressed_image)
            data_dict[f"/obs/{camera_name}"] = padded_compressed_image_list

        print("compress done")
        os.makedirs(self.out_dir,exist_ok=True)
        episode_id = self.get_auto_index(self.out_dir)

        hdf5_path = os.path.join(out_dir, f"episode_{episode_id:05d}.hdf5")

        print(f"Save {hdf5_path}")

        if os.path.exists(hdf5_path):
            print("[ERROR] file exists")
        else:

            with h5py.File(hdf5_path, "w") as ep_data_grp:


                obs = ep_data_grp.create_group("obs")

                camera_names = self.camera_names

                for camera_name in camera_names:
                    obs.create_dataset(camera_name,(length, encode_length_max[camera_name]), dtype='uint8',
                                                                chunks=(1, encode_length_max[camera_name]) )

                for key in data_dict.keys():
                    if key.replace("/obs/","") not in camera_names:
                        first_data = data_dict[key][0]
                        L = (length,) + first_data.shape if isinstance(first_data,np.ndarray) and len(first_data)>1 else (length,)
                        if "obs" in key:
                            obs.create_dataset(key,L)
                        else:
                            ep_data_grp.create_dataset(key,L)
                
                for name, array in data_dict.items():
                    ep_data_grp[name][...] = array

                comlen = ep_data_grp.create_group('compress_len')
                for camera_name in camera_names:
                    _ = comlen.create_dataset(camera_name, (length))
                    ep_data_grp[f"/compress_len/{camera_name}"][...] = encode_length[camera_name]

    
