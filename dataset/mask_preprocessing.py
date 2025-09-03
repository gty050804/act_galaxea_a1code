import numpy as np
import cv2
PREPROCESSING_FUNCTION_REGISTRY = {}

def register_function(name):
    def decorator(func):
        PREPROCESSING_FUNCTION_REGISTRY[name] = func
        return func
    return decorator


@register_function("two_objects")
def two_objects(decompressed_image,gripper=False):
    mask_id = [51,52] # 39,40

    if gripper:
        gripper_mask_id = [29,31,32,43,45,46]
        gripper_mask = np.isin(decompressed_image, gripper_mask_id)
    

    new_mask = np.zeros_like(decompressed_image).astype(np.float32)
    # nonzero_indices = np.argwhere(decompressed_image==mask_id[0])
    # ids = np.random.choice(len(nonzero_indices),int(len(nonzero_indices)*0.8),replace=False)
    # new_mask[nonzero_indices[ids,0],nonzero_indices[ids,1]] = 0.5
    new_mask[decompressed_image==mask_id[0]] = 0.5
    new_mask[decompressed_image==mask_id[1]] = 1
    decompressed_image = new_mask

    if gripper:
        decompressed_image[decompressed_image==0.5] = 0.33
        decompressed_image[decompressed_image==1] = 0.66
        decompressed_image[gripper_mask] = 1

    decompressed_image = decompressed_image[:,:,None]*255

    return decompressed_image

@register_function("one_object")
def one_object(decompressed_image,gripper=False):
    mask_id = [51]   

    if gripper:
        gripper_mask_id = [29,31,32,43,45,46]
        gripper_mask = np.isin(decompressed_image, gripper_mask_id)

    new_mask = np.zeros_like(decompressed_image).astype(np.float32)
    new_mask[decompressed_image==mask_id[0]] = 1
    decompressed_image = new_mask

    decompressed_image = decompressed_image[:,:,None]*255

    if gripper:
        decompressed_image[decompressed_image==0.5] = 0.5
        decompressed_image[gripper_mask] = 1

    return decompressed_image

@register_function("test_tube")
def test_tube_register(decompressed_image,gripper=False):
    # if adjust area of tube

    if gripper:
        gripper_mask_id = [29,31,32,43,45,46]
        gripper_mask = np.isin(decompressed_image, gripper_mask_id)

    mask_id = [56,57] # 39,40
    test_tube_mask = (decompressed_image==mask_id[1])
    test_tube_rack_mask = (decompressed_image==mask_id[0])

    # 寻找试管架的主结构区域
    rack_contours, _ = cv2.findContours(
        test_tube_rack_mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    
    # 创建结构区域掩码
    structural_mask = np.zeros_like(test_tube_rack_mask, dtype=np.float32)
    
    if len(rack_contours) > 0:
        main_rack = max(rack_contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(main_rack)
        
        # 角度标准化修复
        (cx, cy), (w, h), angle = rect
        if w < h:
            w, h = h, w
            angle = (angle + 90) % 180  # 角度归一化到[0,180)
        
        # 动态缩放逻辑
        if angle < 45 or angle > 135:  # 接近水平
            scaled_w, scaled_h = w * 1.0, h * 0.55
        else:  # 接近垂直
            scaled_w, scaled_h = w * 0.55, h * 1.0
        
        # 重建旋转矩形
        scaled_rect = ((cx, cy), (scaled_w, scaled_h), angle)
        scaled_box = cv2.boxPoints(scaled_rect)
        scaled_box = np.int0(scaled_box)
        cv2.drawContours(structural_mask, [scaled_box], 0, 1, -1)

    # 三维投影处理（根据角度调整核方向）
    if structural_mask.sum() > 0:
        kernel_angle = angle if angle <= 45 else angle - 90
        kernel_size = (30, 5) if abs(kernel_angle) < 45 else (5, 30)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
        structural_mask = cv2.dilate(structural_mask, kernel)

    # 合并掩码
    structural_mask_bool = structural_mask.astype(bool)
    tube_in_structure = test_tube_mask & structural_mask_bool
    final_rack_mask = test_tube_rack_mask | tube_in_structure

    # 构建最终图像
    structural_mask = np.zeros_like(test_tube_rack_mask, dtype=np.float32)
    structural_mask[final_rack_mask] = 0.5
    structural_mask[test_tube_mask & ~tube_in_structure] = 1
    decompressed_image = structural_mask

    if gripper:
        decompressed_image[decompressed_image==0.5] = 0.33
        decompressed_image[decompressed_image==1] = 0.66
        decompressed_image[gripper_mask] = 1

    decompressed_image = decompressed_image[:,:,None]*255

    # vis_im = cv2.cvtColor(decompressed_image.astype(np.uint8),cv2.COLOR_GRAY2BGR)
    # cv2.imwrite("vis.jpg",vis_im)

    return decompressed_image


@register_function("put_object")
def put_object_register(decompressed_image,gripper=False):

    if gripper:
        gripper_mask_id = [29,31,32,43,45,46]
        gripper_mask = np.isin(decompressed_image, gripper_mask_id)

    new_mask = np.zeros_like(decompressed_image).astype(np.float32)

    mask_id = [56,57] # 39,40
    new_mask[decompressed_image==mask_id[1]] = 0.5
    new_mask[decompressed_image==mask_id[0]] = 1.

    if gripper:
        decompressed_image[decompressed_image==0.5] = 0.33
        decompressed_image[decompressed_image==1] = 0.66
        decompressed_image[gripper_mask] = 1

    decompressed_image = new_mask[:,:,None]*255

    # vis_im = cv2.cvtColor(decompressed_image.astype(np.uint8),cv2.COLOR_GRAY2BGR)
    # cv2.imwrite("vis.jpg",vis_im)

    return decompressed_image

@register_function("press")
def new_press_register(decompressed_image,gripper=False):

    if gripper:
        gripper_mask_id = [29,31,32,43,45,46]
        gripper_mask = np.isin(decompressed_image, gripper_mask_id)

    new_mask = np.zeros_like(decompressed_image).astype(np.float32)

    mask_id = [56] # 39,40
    # new_mask[decompressed_image==mask_id[1]] = 0.5
    new_mask[decompressed_image==mask_id[0]] = 1.

    if gripper:
        decompressed_image[decompressed_image==0.5] = 0.33
        decompressed_image[decompressed_image==1] = 0.66
        decompressed_image[gripper_mask] = 1

    decompressed_image = new_mask[:,:,None]*255

    # vis_im = cv2.cvtColor(decompressed_image.astype(np.uint8),cv2.COLOR_GRAY2BGR)
    # cv2.imwrite("vis.jpg",vis_im)

    return decompressed_image
@register_function("one_object_sparse")
def one_object_sparse(decompressed_image):
    mask_id = [56]   


    # new_mask = np.zeros_like(decompressed_image).astype(np.float32)
    # new_mask[decompressed_image==mask_id[0]] = 1


    coords = np.stack(np.where(decompressed_image==mask_id[0]),axis=-1).astype(np.int32)

    input_coords_list = []
    input_feats_list = []

    input_coords_list.append(coords)
    input_feats_list.append(np.ones_like(coords[:,:1]).astype(np.float32))

    return input_coords_list,input_feats_list

@register_function("objects_clip_sparse")
def objects_clip_sparse(decompressed_image, clip_feature_dict, target_maps):
    coords_mask_list = []
    feats_mask_list = []
    
    for key, segid in target_maps.items():
        coords = np.stack(np.where(decompressed_image==segid),axis=-1).astype(np.int32)
        N = coords.shape[0]
        coords_mask_list.append(coords)
        feats = clip_feature_dict[key].unsqueeze(0).repeat(N,1).float().numpy()
        feats_mask_list.append(feats)

    input_coords_list = []
    input_feats_list = []

    input_coords_list.append(np.concatenate(coords_mask_list,axis=0))
    input_feats_list.append(np.concatenate(feats_mask_list,axis=0))

    return input_coords_list,input_feats_list
    
    
@register_function("cabinet")
def new_press_register(decompressed_image,gripper=False):

    if gripper:
        gripper_mask_id = [29,31,32,43,45,46]
        gripper_mask = np.isin(decompressed_image, gripper_mask_id)

    new_mask = np.zeros_like(decompressed_image).astype(np.float32)

    mask_id = [56,57] # 39,40
    new_mask[decompressed_image==mask_id[0]] = 1.
    new_mask[decompressed_image==mask_id[1]] = 1.
    
    if gripper:
        decompressed_image[decompressed_image==0.5] = 0.33
        decompressed_image[decompressed_image==1] = 0.66
        decompressed_image[gripper_mask] = 1

    decompressed_image = new_mask[:,:,None]*255

    # vis_im = cv2.cvtColor(decompressed_image.astype(np.uint8),cv2.COLOR_GRAY2BGR)
    # cv2.imwrite("vis.jpg",vis_im)

    return decompressed_image


@register_function("objects_clip_sparse")
def objects_clip_sparse(decompressed_image, clip_feature_dict, target_maps,gripper=False):
    coords_mask_list = []
    feats_mask_list = []
    
    for key, segid in target_maps.items():
        coords = np.stack(np.where(decompressed_image==segid),axis=-1).astype(np.int32)
        N = coords.shape[0]
        coords_mask_list.append(coords)
        feats = clip_feature_dict[key].unsqueeze(0).repeat(N,1).float().numpy()
        feats_mask_list.append(feats)

    input_coords_list = []
    input_feats_list = []

    input_coords_list.append(np.concatenate(coords_mask_list,axis=0))
    input_feats_list.append(np.concatenate(feats_mask_list,axis=0))

    return input_coords_list,input_feats_list
    
    
@register_function("null")
def null_register(decompressed_image,gripper=False):

    new_mask = np.zeros_like(decompressed_image).astype(np.float32)

    decompressed_image = new_mask[:,:,None]*255

    return decompressed_image



@register_function("pour_water")
def put_object_register(decompressed_image,gripper=False):

    if gripper:
        gripper_mask_id = [29,31,32,43,45,46]
        gripper_mask = np.isin(decompressed_image, gripper_mask_id)

    new_mask = np.zeros_like(decompressed_image).astype(np.float32)

    new_mask[decompressed_image==58] = 1. # beaker
    # new_mask[decompressed_image==mask_id[0]] = 1

    mask_id = [56,57] # 39,40
    test_tube_mask = (decompressed_image==mask_id[1])
    test_tube_rack_mask = (decompressed_image==mask_id[0])

    # 寻找试管架的主结构区域
    rack_contours, _ = cv2.findContours(
        test_tube_rack_mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    
    # 创建结构区域掩码
    structural_mask = np.zeros_like(test_tube_rack_mask, dtype=np.float32)
    
    if len(rack_contours) > 0:
        main_rack = max(rack_contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(main_rack)
        
        # 角度标准化修复
        (cx, cy), (w, h), angle = rect
        if w < h:
            w, h = h, w
            angle = (angle + 90) % 180  # 角度归一化到[0,180)
        
        # 动态缩放逻辑
        if angle < 45 or angle > 135:  # 接近水平
            scaled_w, scaled_h = w * 1.0, h * 0.55
        else:  # 接近垂直
            scaled_w, scaled_h = w * 0.55, h * 1.0
        
        # 重建旋转矩形
        scaled_rect = ((cx, cy), (scaled_w, scaled_h), angle)
        scaled_box = cv2.boxPoints(scaled_rect)
        scaled_box = np.int0(scaled_box)
        cv2.drawContours(structural_mask, [scaled_box], 0, 1, -1)

    # 三维投影处理（根据角度调整核方向）
    if structural_mask.sum() > 0:
        kernel_angle = angle if angle <= 45 else angle - 90
        kernel_size = (30, 5) if abs(kernel_angle) < 45 else (5, 30)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
        structural_mask = cv2.dilate(structural_mask, kernel)

    # 合并掩码
    structural_mask_bool = structural_mask.astype(bool)
    tube_in_structure = test_tube_mask & structural_mask_bool
    final_rack_mask = test_tube_rack_mask | tube_in_structure

    # 构建最终图像
    new_mask[final_rack_mask] = 0.33
    new_mask[test_tube_mask & ~tube_in_structure] = 0.66
    decompressed_image = new_mask

    if gripper:
        decompressed_image[decompressed_image==0.5] = 0.33
        decompressed_image[decompressed_image==1] = 0.66
        decompressed_image[gripper_mask] = 1

    decompressed_image = decompressed_image[:,:,None]*255

    # vis_im = cv2.cvtColor(decompressed_image.astype(np.uint8),cv2.COLOR_GRAY2BGR)
    # cv2.imwrite("vis.jpg",vis_im)

    return decompressed_image