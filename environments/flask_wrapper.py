from flask import Flask, request, jsonify
import base64
import os
import cv2
import numpy as np
import threading
from viser_wrapper import ViserWrapper
class FlaskWrapper:
    server: Flask = None
    thread = None
    reset_lang = False  
    ViserUtils:ViserWrapper = None
    def __init__(self):
        pass

    @staticmethod
    def start(ViserUtils, host_name="0.0.0.0",port=5000):
        FlaskWrapper.ViserUtils = ViserUtils
        if FlaskWrapper.server is not None:
            print("Flask server is already running.")
            return
        app = Flask(__name__)
        FlaskWrapper.server = app
        def app_run():
            FlaskWrapper.server.run(host=host_name, port=port)
        
        FlaskWrapper.thread = threading.Thread(target=app_run,daemon=True).start()

        # register
        @app.route('/dual_skills', methods=['POST'])
        def _():
            data = request.get_json()


            payload =  data

            all_objects_categories = payload.get("all_objects_categories", [])
            The_subtasks = payload.get("The_subtasks", [])
            verb_list_left = payload.get("verb_list_left", [])
            noun_list_left = payload.get("noun_list_left", [])
            verb_list_right = payload.get("verb_list_right", [])
            noun_list_right = payload.get("noun_list_right", [])

            FlaskWrapper.ViserUtils.reset_lang = True
            

            return "ok"

    @staticmethod
    def get_flag():
        return dict(
            reset_lang=FlaskWrapper.reset_lang
        )