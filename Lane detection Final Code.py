import argparse
import os
import sys
import cv2
import numpy as np
import Utilities

curveList = []
avgVal=10

def getLaneCurve(img, display=2):
    imgCopy = img.copy()
    imgResult = img.copy()

    #### STEP 1 (thresh holding)
    imgThres = Utilities.thresholding(img)

    #### STEP 2
    hT, wT, c = img.shape
    points = Utilities.valTrackbars()
    imgWarp = Utilities.warpImg(imgThres,points,wT,hT)
    imgWarpPoints = Utilities.drawPoints(imgCopy,points)

    #### STEP 3
    middlePoint,imgHist = Utilities.getHistogram(imgWarp,display=True,minPer=0.5,region=4)
    curveAveragePoint, imgHist = Utilities.getHistogram(imgWarp, display=True, minPer=0.9)
    curveRaw = curveAveragePoint - middlePoint

    #### SETP 4
    curveList.append(curveRaw)
    if len(curveList)>avgVal:
        curveList.pop(0)
    curve = int(sum(curveList)/len(curveList))

    #### STEP 5
    if display != 0:
        imgInvWarp = Utilities.warpImg(imgWarp, points, wT, hT, inv=True)
        imgInvWarp = cv2.cvtColor(imgInvWarp, cv2.COLOR_GRAY2BGR)
        imgInvWarp[0:hT // 3, 0:wT] = 0, 0, 0
        imgLaneColor = np.zeros_like(img)
        imgLaneColor[:] = 0, 255, 0
        imgLaneColor = cv2.bitwise_and(imgInvWarp, imgLaneColor)
        imgResult = cv2.addWeighted(imgResult, 1, imgLaneColor, 1, 0)
        midY = 450
        cv2.putText(imgResult, str(curve), (wT // 2 - 80, 85), cv2.FONT_HERSHEY_COMPLEX, 2, (255, 0, 255), 3)
        cv2.line(imgResult, (wT // 2, midY), (wT // 2 + (curve * 3), midY), (255, 0, 255), 5)
        cv2.line(imgResult, ((wT // 2 + (curve * 3)), midY - 25), (wT // 2 + (curve * 3), midY + 25), (0, 255, 0), 5)
        for x in range(-30, 30):
            w = wT // 20
            cv2.line(imgResult, (w * x + int(curve // 50), midY - 10),
                     (w * x + int(curve // 50), midY + 10), (0, 0, 255), 2)
        #fps = cv2.getTickFrequency() / (cv2.getTickCount() - timer);
        #cv2.putText(imgResult, 'FPS ' + str(int(fps)), (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (230, 50, 50), 3);
    if display == 2:
        imgStacked = Utilities.stackImages(0.7, ([img, imgWarpPoints, imgWarp],
                                             [imgHist, imgLaneColor, imgResult]))
        cv2.imshow('ImageStack', imgStacked)
    elif display == 1:
        cv2.imshow('Resutlt', imgResult)

    #### NORMALIZATION
    curve = curve/100
    if curve > 1: curve = 1
    if curve < -1: curve = -1

    return curve


def getLaneCurveNN(img, models):
    """
    Run the full NN pipeline on a single BGR frame.

    Parameters
    ----------
    img : np.ndarray
        BGR uint8 frame of any spatial size.
    models : dict
        Keys: 'weather_classifier', 'image_enhancer', 'steering_net'.
        Values: loaded tf.keras.Model instances.

    Returns
    -------
    tuple
        (steering_float, weather_class_name, enhanced_img_array)
        - steering_float    : float in [-1, 1]
        - weather_class_name: str, one of WEATHER_CLASSES
        - enhanced_img_array: np.ndarray (224, 224, 3) float32 [0, 1]
    """
    import tensorflow as tf
    from models.weather_classifier import WEATHER_CLASSES

    # Preprocess: BGR → RGB, resize to 224x224, normalise, add batch dim
    rgb = img[:, :, ::-1].copy()
    resized = cv2.resize(rgb, (224, 224)).astype(np.float32) / 255.0
    input_tensor = tf.expand_dims(tf.constant(resized), axis=0)  # (1, 224, 224, 3)

    # Run weather classifier → [weather_probs (1,5), condition_embedding (1,64)]
    weather_probs, condition_embedding = models['weather_classifier'](
        input_tensor, training=False
    )
    weather_class_idx = int(np.argmax(weather_probs.numpy(), axis=-1)[0])
    weather_class_name = WEATHER_CLASSES[weather_class_idx]

    # Run image enhancer → enhanced_img (1, 224, 224, 3)
    enhanced_img = models['image_enhancer'](
        {'image_input': input_tensor, 'condition_input': condition_embedding},
        training=False,
    )

    # Run steering net → steering_angle (1, 1)
    steering_tensor = models['steering_net'](
        {'image_input': enhanced_img, 'condition_input': condition_embedding},
        training=False,
    )
    steering_float = float(steering_tensor.numpy()[0, 0])

    enhanced_img_array = enhanced_img.numpy()[0]  # (224, 224, 3)
    return steering_float, weather_class_name, enhanced_img_array


def getLaneCurveHybrid(img, models):
    """
    Combine the classical CV steering with the NN steering via the fusion MLP.

    Parameters
    ----------
    img : np.ndarray
        BGR uint8 frame of any spatial size.
    models : dict
        Keys: 'weather_classifier', 'image_enhancer', 'steering_net',
              'fusion_model'.
        Values: loaded tf.keras.Model instances.

    Returns
    -------
    tuple
        (fused_steering, cv_steering, nn_steering, weather_name)
        All steering values are floats in [-1, 1].
    """
    import tensorflow as tf
    from models.weather_classifier import WEATHER_CLASSES

    # CV steering — resize to 480x240 for the headless pipeline
    img_cv = cv2.resize(img, (480, 240))
    cv_steering = Utilities.getLaneCurveHeadless(img_cv)

    # NN steering + condition embedding
    rgb = img[:, :, ::-1].copy()
    resized = cv2.resize(rgb, (224, 224)).astype(np.float32) / 255.0
    input_tensor = tf.expand_dims(tf.constant(resized), axis=0)  # (1, 224, 224, 3)

    weather_probs, condition_embedding = models['weather_classifier'](
        input_tensor, training=False
    )
    weather_class_idx = int(np.argmax(weather_probs.numpy(), axis=-1)[0])
    weather_name = WEATHER_CLASSES[weather_class_idx]

    enhanced_img = models['image_enhancer'](
        {'image_input': input_tensor, 'condition_input': condition_embedding},
        training=False,
    )
    steering_tensor = models['steering_net'](
        {'image_input': enhanced_img, 'condition_input': condition_embedding},
        training=False,
    )
    nn_steering = float(steering_tensor.numpy()[0, 0])

    # Fusion MLP
    cv_t = tf.constant([[cv_steering]], dtype=tf.float32)   # (1, 1)
    nn_t = tf.constant([[nn_steering]], dtype=tf.float32)   # (1, 1)
    fused_tensor = models['fusion_model'](
        {
            'cv_steering': cv_t,
            'nn_steering': nn_t,
            'condition_embedding': condition_embedding,
        },
        training=False,
    )
    fused_steering = float(fused_tensor.numpy()[0, 0])

    return fused_steering, cv_steering, nn_steering, weather_name


def getLaneCurveFuzzyHybrid(img, models, fuzzy_system):
    """
    Combine CV and NN steering via fuzzy logic inference.

    Uses weather severity and steering disagreement as fuzzy inputs to
    decide how much to trust the neural network vs the classical pipeline.

    Parameters
    ----------
    img : np.ndarray
        BGR uint8 frame of any spatial size.
    models : dict
        Keys: 'weather_classifier', 'image_enhancer', 'steering_net'.
        Values: loaded tf.keras.Model instances.
    fuzzy_system : FuzzyFusion
        Initialised fuzzy inference system from models.fuzzy_fusion.

    Returns
    -------
    tuple
        (fused_steering, cv_steering, nn_steering, weather_name,
         nn_trust, weather_severity)
        All steering values are floats in [-1, 1].
        nn_trust in [0, 1], weather_severity in [0, 1].
    """
    import tensorflow as tf
    from models.weather_classifier import WEATHER_CLASSES

    # CV steering
    img_cv = cv2.resize(img, (480, 240))
    cv_steering = Utilities.getLaneCurveHeadless(img_cv)

    # NN steering + weather probs
    rgb = img[:, :, ::-1].copy()
    resized = cv2.resize(rgb, (224, 224)).astype(np.float32) / 255.0
    input_tensor = tf.expand_dims(tf.constant(resized), axis=0)

    weather_probs, condition_embedding = models['weather_classifier'](
        input_tensor, training=False
    )
    weather_probs_np = weather_probs.numpy()[0]  # (5,)
    weather_class_idx = int(np.argmax(weather_probs_np))
    weather_name = WEATHER_CLASSES[weather_class_idx]

    enhanced_img = models['image_enhancer'](
        {'image_input': input_tensor, 'condition_input': condition_embedding},
        training=False,
    )
    steering_tensor = models['steering_net'](
        {'image_input': enhanced_img, 'condition_input': condition_embedding},
        training=False,
    )
    nn_steering = float(steering_tensor.numpy()[0, 0])

    # Fuzzy fusion
    result = fuzzy_system.fuse(cv_steering, nn_steering, weather_probs_np)

    return (
        result['fused_steering'],
        cv_steering,
        nn_steering,
        weather_name,
        result['nn_trust'],
        result['weather_severity'],
    )


if __name__ == '__main__':
    # ---------------------------------------------------------------
    # Argument parsing
    # ---------------------------------------------------------------
    parser = argparse.ArgumentParser(description="WeatherLane-Net lane detection")
    parser.add_argument(
        "--mode",
        choices=["cv", "nn", "hybrid", "fuzzy_hybrid"],
        default="cv",
        help="Pipeline mode: cv (classical), nn (neural), hybrid (MLP fusion), fuzzy_hybrid (fuzzy logic fusion). Default: cv",
    )
    parser.add_argument(
        "--video",
        type=int,
        default=0,
        help="Index of test video to open (0-3). Default: 0",
    )
    args = parser.parse_args()

    # ---------------------------------------------------------------
    # Video files
    # ---------------------------------------------------------------
    VIDEO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_videos")
    VIDEOS = [
        os.path.join(VIDEO_DIR, "solidWhiteRight.mp4"),   # 0: clear, white lanes
        os.path.join(VIDEO_DIR, "solidYellowLeft.mp4"),    # 1: clear, yellow lanes
        os.path.join(VIDEO_DIR, "challenge.mp4"),          # 2: shadows, curves
        os.path.join(VIDEO_DIR, "testvideo2.mp4"),         # 3: clear road
        os.path.join(VIDEO_DIR, "night_fog.mp4"),          # 4: night + fog
        os.path.join(VIDEO_DIR, "rain_driving.mp4"),       # 5: rain (download manually)
        os.path.join(VIDEO_DIR, "night_highway.mp4"),      # 6: night (download manually)
    ]
    # Filter to only videos that exist
    VIDEOS = [v for v in VIDEOS if os.path.isfile(v)]
    if not VIDEOS:
        print("No test videos found in test_videos/")
        sys.exit(1)

    videoIdx = args.video % len(VIDEOS)
    videoPath = VIDEOS[videoIdx]
    print(f"Mode   : {args.mode}")
    print(f"Playing: {os.path.basename(videoPath)}")
    print("Press 'q' to quit, 'n' for next video")

    # ---------------------------------------------------------------
    # Load NN models if required
    # ---------------------------------------------------------------
    SAVED_MODELS_DIR = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "saved_models"
    )
    nn_models = None
    fuzzy_system = None

    if args.mode in ("nn", "hybrid", "fuzzy_hybrid"):
        # Ensure project root on path so model imports work
        _root = os.path.dirname(os.path.abspath(__file__))
        if _root not in sys.path:
            sys.path.insert(0, _root)

        import tensorflow as tf
        from models.cbam import CBAMBlock

        required = {
            "weather_classifier": "weather_classifier.keras",
            "image_enhancer":     "image_enhancer.keras",
            "steering_net":       "steering_net.keras",
        }
        if args.mode == "hybrid":
            required["fusion_model"] = "fusion_model.keras"
        # fuzzy_hybrid does NOT need fusion_model.keras — it uses fuzzy rules

        missing = [
            name
            for name, fname in required.items()
            if not os.path.isfile(os.path.join(SAVED_MODELS_DIR, fname))
        ]
        if missing:
            print(
                "\nERROR: The following saved models were not found in saved_models/:\n"
                + "".join(f"  - {m}\n" for m in missing)
                + "\nTrain all models first:\n"
                "  python3 training/train_weather.py\n"
                "  python3 training/train_enhancer.py\n"
                "  python3 training/train_steering.py\n"
                + (
                    "  python3 training/train_fusion.py\n"
                    if args.mode == "hybrid"
                    else ""
                )
            )
            sys.exit(1)

        print("Loading saved models ...")
        nn_models = {}
        nn_models["weather_classifier"] = tf.keras.models.load_model(
            os.path.join(SAVED_MODELS_DIR, "weather_classifier.keras")
        )
        nn_models["image_enhancer"] = tf.keras.models.load_model(
            os.path.join(SAVED_MODELS_DIR, "image_enhancer.keras")
        )
        nn_models["steering_net"] = tf.keras.models.load_model(
            os.path.join(SAVED_MODELS_DIR, "steering_net.keras"),
            custom_objects={"CBAMBlock": CBAMBlock},
        )
        if args.mode == "hybrid":
            nn_models["fusion_model"] = tf.keras.models.load_model(
                os.path.join(SAVED_MODELS_DIR, "fusion_model.keras")
            )
        if args.mode == "fuzzy_hybrid":
            from models.fuzzy_fusion import build_fuzzy_fusion
            fuzzy_system = build_fuzzy_fusion()
            print("Fuzzy inference system built (no training needed).")
        print("Models loaded.")

    # ---------------------------------------------------------------
    # Open video capture
    # ---------------------------------------------------------------
    cap = cv2.VideoCapture(videoPath)
    if not cap.isOpened():
        print(f"Error: Could not open video {videoPath}")
        sys.exit(1)

    intialTrackBarVals = [102, 80, 20, 214]
    if args.mode == "cv":
        # CV mode uses trackbars for interactive warp tuning
        Utilities.initializeTrackbars(intialTrackBarVals)

    frameCounter = 0

    # ---------------------------------------------------------------
    # Main loop
    # ---------------------------------------------------------------
    while True:
        frameCounter += 1
        if cap.get(cv2.CAP_PROP_FRAME_COUNT) == frameCounter:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frameCounter = 0

        success, img = cap.read()
        if not success or img is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frameCounter = 0
            continue

        img = cv2.resize(img, (480, 240))

        if args.mode == "cv":
            # Unchanged original behaviour
            curve = getLaneCurve(img, display=2)
            print(f"Steering: {curve:.2f}")

        elif args.mode == "nn":
            steering, weather_name, _ = getLaneCurveNN(img, nn_models)
            print(f"Steering (NN): {steering:.3f}  Weather: {weather_name}")
            # Annotate frame
            disp = img.copy()
            cv2.putText(
                disp,
                f"Mode: nn",
                (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2,
            )
            cv2.putText(
                disp,
                f"Weather: {weather_name}",
                (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2,
            )
            cv2.putText(
                disp,
                f"Steer: {steering:.3f}",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2,
            )
            cv2.imshow("WeatherLane-Net [nn]", disp)

        elif args.mode == "hybrid":
            fused, cv_s, nn_s, weather_name = getLaneCurveHybrid(img, nn_models)
            print(
                f"Steering  CV: {cv_s:.3f}  NN: {nn_s:.3f}  "
                f"Fused: {fused:.3f}  Weather: {weather_name}"
            )
            disp = img.copy()
            cv2.putText(
                disp,
                "Mode: hybrid",
                (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1,
            )
            cv2.putText(
                disp,
                f"Weather: {weather_name}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
            )
            cv2.putText(
                disp,
                f"CV: {cv_s:.3f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1,
            )
            cv2.putText(
                disp,
                f"NN: {nn_s:.3f}",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1,
            )
            cv2.putText(
                disp,
                f"Fused: {fused:.3f}",
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1,
            )
            cv2.imshow("WeatherLane-Net [hybrid]", disp)

        else:  # fuzzy_hybrid
            fused, cv_s, nn_s, weather_name, nn_trust, severity = \
                getLaneCurveFuzzyHybrid(img, nn_models, fuzzy_system)
            print(
                f"Steering  CV: {cv_s:.3f}  NN: {nn_s:.3f}  "
                f"Fuzzy: {fused:.3f}  Trust(NN): {nn_trust:.2f}  "
                f"Severity: {severity:.2f}  Weather: {weather_name}"
            )
            disp = img.copy()
            cv2.putText(
                disp,
                "Mode: fuzzy_hybrid",
                (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1,
            )
            cv2.putText(
                disp,
                f"Weather: {weather_name} (sev={severity:.2f})",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
            )
            cv2.putText(
                disp,
                f"CV: {cv_s:.3f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1,
            )
            cv2.putText(
                disp,
                f"NN: {nn_s:.3f}",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1,
            )
            cv2.putText(
                disp,
                f"Fuzzy: {fused:.3f} (trust={nn_trust:.2f})",
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1,
            )
            cv2.imshow("WeatherLane-Net [fuzzy_hybrid]", disp)

        key = cv2.waitKey(20) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('n'):
            videoIdx = (videoIdx + 1) % len(VIDEOS)
            videoPath = VIDEOS[videoIdx]
            print(f"\nSwitching to: {os.path.basename(videoPath)}")
            cap.release()
            cap = cv2.VideoCapture(videoPath)
            frameCounter = 0
            curveList.clear()

    cap.release()
    cv2.destroyAllWindows()
