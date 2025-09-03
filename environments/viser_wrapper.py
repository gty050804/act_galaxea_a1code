import viser
import numpy as np
import cv2
import time
from .flask_wrapper import FlaskWrapper

class ViserWrapper:
    server:viser.ViserServer = None
    start = False
    end = True
    reset_lang = False
    input_boxes = None
    buttons = None
    ims_shows = None
    ims_shows_loc = None

    
    def __init__(self):
        pass
    @staticmethod
    def add_input_box(folder,input_boxes,default_value="1 : trans_beaker"):
        with folder:
            i = len(input_boxes)
            checkbox = ViserWrapper.server.gui.add_checkbox(
                f"use_{i}",True)
            input_box = ViserWrapper.server.gui.add_text(
                f"target_{i}",
                initial_value=default_value,
                hint="segid : name"
            )
            input_boxes.append([checkbox, input_box])
    @staticmethod
    def remove_input_box(input_boxes):
        if len(input_boxes) > 0:
            input_boxes[-1][0].visible = False
            input_boxes[-1][1].visible = False
            input_boxes.pop()
    @staticmethod
    def namedWindow():
        ViserWrapper.server = viser.ViserServer()
        ViserWrapper.buttons = [ViserWrapper.server.gui.add_button("start"),
                                ViserWrapper.server.gui.add_button("end"),
                                ViserWrapper.server.gui.add_button("reset_skill_and_targets"),
                                ViserWrapper.server.gui.add_button("pause")]
        
        FlaskWrapper.start(ViserWrapper) # robot-based
        def get_targets_gui():
            folder = ViserWrapper.server.gui.add_folder("targets")
            with folder:
                add_button = ViserWrapper.server.gui.add_button(f"add")

                remove_button = ViserWrapper.server.gui.add_button(f"remove")
                input_boxes = []

                @add_button.on_click
                def _(_):
                    ViserWrapper.add_input_box(folder, input_boxes)
                @remove_button.on_click
                def _(_):
                    ViserWrapper.remove_input_box(input_boxes)
            guis = dict(
                input_boxes=input_boxes,
                add_button=add_button,
                remove_button=remove_button,
                folder=folder
            )
            return guis
        with ViserWrapper.server.gui.add_folder("left"):
            left_skill=ViserWrapper.server.gui.add_text(
                "left skill",
                initial_value="grasp",
                hint="skill name, or null"
            )
            left_targets=get_targets_gui()
        with ViserWrapper.server.gui.add_folder("right"):
            right_skill=ViserWrapper.server.gui.add_text(
                "right skill",
                initial_value="null",
                hint="skill name, or null"
            )
            right_targets=get_targets_gui()
        ViserWrapper.input_boxes = dict(
            left_skill=left_skill,
            left_targets=left_targets,
            right_skill=right_skill,
            right_targets=right_targets
        )

        button = ViserWrapper.buttons[0]
        ViserWrapper.ims_shows = []
        ViserWrapper.ims_shows_loc = []
        ViserWrapper.start = False
        ViserWrapper.end = False
        ViserWrapper.reset_lang = False
        @button.on_click
        def _(_) -> None:
            ViserWrapper.start = True
        button = ViserWrapper.buttons[1]
        @button.on_click
        def _(_) -> None:
            ViserWrapper.end = True
        
        button = ViserWrapper.buttons[2]
        @button.on_click
        def _(_) -> None:
            ViserWrapper.reset_lang = True

        button = ViserWrapper.buttons[3]
        @button.on_click
        def _(_) -> None:
            ViserWrapper.start = False
        

    @staticmethod
    def reset():
        ViserWrapper.start = False
        ViserWrapper.end = False
        ViserWrapper.reset_lang = False
        while not ViserWrapper.start:
            time.sleep(0.01)
        
    
    @staticmethod
    def imshow(name,im):

        if ViserWrapper.server is None:
            raise RuntimeError("Viser server not initialized. Call namedWindow() first.")
        
        if name not in ViserWrapper.ims_shows:
            idx = len(ViserWrapper.ims_shows)
            if idx > 0:
                last_x = ViserWrapper.ims_shows_loc[-1][0]
            else:
                last_x = 0
            location = [last_x-im.shape[1]/100,0.,0]
            ViserWrapper.ims_shows.append(name)
            ViserWrapper.ims_shows_loc.append(location)
        else:
            idx = ViserWrapper.ims_shows.index(name)
        loc_x = ViserWrapper.ims_shows_loc[idx][0]
        ViserWrapper.server.scene.add_image(
            name=name,
            image=cv2.cvtColor(im, cv2.COLOR_BGR2RGB),
            render_width=im.shape[1]/100,
            render_height=im.shape[0]/100,
            format="jpeg",
            position=np.asarray([loc_x+im.shape[1]/200, 0, 0]),
            wxyz=np.asarray([0,0,1,0]),
        )

        # time.sleep(0.1)
    
    @staticmethod
    def waitKey(sleep_time):
        while not ViserWrapper.start:
            time.sleep(0.01)
        if sleep_time < 0:
            ViserWrapper.start = False
            return ViserWrapper.end, ViserWrapper.reset_lang
        time.sleep(sleep_time)
        return ViserWrapper.end, ViserWrapper.reset_lang
    
    @staticmethod
    def get_skill_and_targets():
        if ViserWrapper.input_boxes is None:
            raise RuntimeError("Viser input boxes not initialized. Call namedWindow() first.")
        
        def process(value):
            boxes = value["input_boxes"]
            object_dict = dict()
            for check,target in boxes:
                if check.value:
                    key,value = target.value.split(':')
                    key = int(key.strip())
                    object_dict[key] = value.strip()
            return object_dict

        left_skill = ViserWrapper.input_boxes["left_skill"].value
        left_targets = process(ViserWrapper.input_boxes["left_targets"])
        right_skill = ViserWrapper.input_boxes["right_skill"].value
        right_targets = process(ViserWrapper.input_boxes["right_targets"])
        
        return left_skill, left_targets, right_skill, right_targets


    @staticmethod
    def closeAllWindows():
        if ViserWrapper.server is not None:
            ViserWrapper.server.stop()
            ViserWrapper.buttons = None
            ViserWrapper.server = None
            ViserWrapper.ims_shows = None
            ViserWrapper.ims_shows_loc = None
            ViserWrapper.input_boxes = None
        else:
            raise RuntimeError("Viser server not initialized. Call namedWindow() first.")



