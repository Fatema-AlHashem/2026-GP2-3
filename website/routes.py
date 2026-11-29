from flask import render_template, request, redirect, url_for
from website.session import *
from model.query import *
from pathlib import Path
import operating_profile as profile
from media_upload import GIB, UploadTooLarge, copy_limited, probe_mp4
from flask import flash, current_app, g, session
from model import account_security as auth
from model.evidence import clip_details, find_evidence, recording_grants, recording_visible, register_recording, regular_under
from alert_video import browser_clip, ClipError, ClipToolError
import media_crypto
from website.protected_media import media_problem, send_media
from contextlib import closing
from flask import make_response, send_file
import os
import re
import secrets
import sqlite3
import threading
import uuid
from werkzeug.utils import secure_filename
from live_camera import HIDDEN, camera_display, expand_shorthand, live_source, normalize_camera_source, probe_live_camera
import browser_camera
from threat_levels import DepartureRule
from display_time import display_timestamp, timestamp_parts


def camera_settings(form, saved=None):
    """(name, source, type, pending browser link). ``saved`` is the camera being updated."""
    name = (form.get('name') or '').strip()
    camera_type = (form.get('camera_type') or '').strip().lower()
    source = (form.get('source') or '').strip()
    if not name:
        raise ValueError('Enter a camera name.')
    if camera_type == 'usb' and browser_camera.enabled():
        # Hosted server: a webcam chosen from this computer's camera list, sent by this browser.
        source, pending = browser_camera.prepare(form, saved[2] if saved and saved[3] == 'usb' else None)
        live_source(source, camera_type)
        return name, source, camera_type, pending
    if camera_type == 'ip' and saved and saved[3] == 'ip' and source == camera_display(saved[2]):
        source = saved[2]  # unchanged; hidden credentials are kept
    elif camera_type == 'ip':
        if HIDDEN in source:
            raise ValueError(f'Retype the hidden password or parameters (shown as {HIDDEN}).')
        source = normalize_camera_source(source)
    resolved = live_source(source, camera_type)
    if camera_type == 'usb':
        source = str(resolved)
    return name, source, camera_type, None


def camera_conflict(name, source, camera_type, camera_id=None):
    # IP sources have already passed network validation in camera_settings. Comparing
    # saved endpoints must not need DNS or a route to any other camera.
    def endpoint(value, kind):
        if kind == 'ip':
            value = (value or '').strip()
            return expand_shorthand(value) or value
        return live_source(value, kind)

    resolved = endpoint(source, camera_type)
    for saved in get_all_cameras():
        if saved[0] == camera_id:
            continue
        if saved[1] == name:
            return 'Camera name already exists'
        if saved[3] != camera_type:
            continue
        try:
            saved_source = endpoint(saved[2], saved[3])
        except ValueError:
            continue
        if saved_source == resolved:
            return 'Camera source already exists'
    return None



def register_routes(app):
    from website.browser_security import csrf_token
    app.jinja_env.globals.update(csrf_token=csrf_token, replay_handle=replay_handle, camera_display=camera_display)
    app.add_template_filter(display_timestamp)
    app.add_template_filter(timestamp_parts)
    camera_registration_lock = threading.Lock()
    mail_slots = threading.BoundedSemaphore(2)

    browser_camera.install(app)
    app.jinja_env.globals['browser_cameras'] = browser_camera.enabled()
    from security_analysis import bp as security_analysis_blueprint
    app.register_blueprint(security_analysis_blueprint)
    from batch_processing import bp as batch_processing_blueprint
    app.register_blueprint(batch_processing_blueprint)
    from paired_routes import bp as paired_blueprint
    app.register_blueprint(paired_blueprint)
    try:
        # Behavioural learning routes (operator feedback + advisory assessment). Optional: Eyecept runs without them.
        from behaviour_learning.web import bp as behaviour_learning_blueprint
        app.register_blueprint(behaviour_learning_blueprint)
    except Exception as exc:
        print(f'[BEHAVIOUR] routes not loaded: {exc}', flush=True)

    def live_worker_resolver(camera_id):
        """Build the live worker factory when the hub starts it (by an operator or a viewer)."""
        import camera as camera_module

        def resolve_live_worker():
            # Reload registration as well as model settings when the worker is
            # started, under the camera's configuration lock.
            saved = get_camera_by_id(camera_id)
            if not saved or saved[5] != 1:
                return lambda: iter(()), None
            try:
                source = live_source(saved[2], saved[3])
            except ValueError:
                return lambda: iter(()), None

            def report_health(status):
                try:
                    record_camera_health(camera_id, saved[2], saved[3], status)
                except sqlite3.Error:
                    app.logger.exception('Could not save connectivity for camera %s', camera_id)

            current = camera_module.get_hand_debug_mode(camera_id)
            current['video'] = None
            current['session_id'] = None
            current['stream_id'] = camera_module.get_camera_state(camera_id)['stream_id']
            current['report_live_health'] = report_health
            current['recording_callback'] = lambda video, metadata: register_recording(video, camera_id, None)
            return (lambda: generate_frames(source, camera_id, debug_config_override=current),
                    (saved[2], saved[3], current['model'], current.get('reid_mode', 'legacy'),
                     bool(current.get('estimated_hands', False)), bool(current.get('person_debug', False)),
                     bool(current.get('head_arrows', False)), current.get('departure_mode', 'frames'),
                     current.get('departure_value', 2)))
        return resolve_live_worker

    @app.route("/")
    def index():
        if not is_login():
            return redirect(url_for("choose_user"))

        if is_admin():
            return redirect(url_for("users_list"))

        if is_operator():
            return redirect(url_for("operator_monitoring_default"))

        if is_field():
            return redirect(url_for("field_alerts"))

        return redirect(url_for("choose_user"))

    @app.route("/choose_user")
    def choose_user():
        return render_template("choose_user.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        role = request.args.get("role", "")

        if request.method == "GET":
            return render_template("login.html", role=role)

        email = request.form.get("email")

        if not email or len(email) > 254 or not auth.EMAIL.fullmatch(email):
            return redirect(url_for("login", role=role))
            


        password = request.form.get("password")

        if not auth.allow_attempt(app.secret_key, 'login', request.remote_addr or '', email, (60, 12), 300):
            return render_template("login.html", error="Please try again later.", role=role), 429
        user = verify_user(email, password, role)

        if not user or not begin_login(user):
            return render_template(
                "login.html", error="Wrong email or password", role=role, email=email
            )

        return redirect(url_for("index"))

    @app.post("/logout")
    def logout_route():
        logout()
        return redirect(url_for("choose_user"))

    # =========================
    # ADMIN
    # =========================

    @app.route("/users_list")
    def users_list():
        if not is_login() or not is_admin():
            return redirect(url_for("login"))

        users = get_all_users()
        return render_template("users_list.html", users=users)

    @app.route("/user_add", methods=["GET", "POST"])
    def user_add():

        if not is_login() or not is_admin():
            return redirect(url_for("login"))

        if request.method == "GET":
              return render_template(
                    "user_add.html",
                    user=get_user_by_id(get_user_id())
                )

        name = request.form.get("name")
        email = request.form.get("email")

        if not email or len(email) > 254 or not auth.EMAIL.fullmatch(email):
            return redirect(url_for("user_add"))



        password = request.form.get("password")
        re_password = request.form.get("re_password")
        role = request.form.get("role")
        phone = request.form.get("phone") or None

        if phone:
            existing_phone = get_user_by_phone(phone)
            if existing_phone:
                return render_template(
                    "user_add.html",
                    error="Phone number already exists",
                    name=name,
                    email=email,
                    form_role=role,
                    phone=phone,
                )



        if role == "Security Field":
            password = secrets.token_urlsafe(32) + "aA1!"
            re_password = password

        if password != re_password:
            return render_template(
                "user_add.html",
                error="Password not match",
                name=name,
                email=email,
                form_role=role,
                phone=phone,
            )

        if role not in ('Security Operator', 'Security Field') or not auth.strong_password(password):
            return render_template('user_add.html', error=auth.PASSWORD_HELP, name=name,
                                   email=email, form_role=role, phone=phone), 400
        success = create_user(name, email, password, role, phone)

        if not success:
            return render_template(
                "user_add.html",
                error="Email or phone number already exists",
                name=name,
                email=email,
                form_role=role,
                phone=phone,
            )

        return render_template("user_add.html", success="User added successfully")
        




    @app.route("/user_update/<int:user_id>", methods=["GET", "POST"])
    def user_update(user_id):

        if not is_login() or not is_admin():
            return redirect(url_for("login"))

        user = get_user_by_id(user_id)

        if not user:
            return redirect(url_for("users_list"))

        if request.method == "GET":
            return render_template("user_update.html", user=user)

        name = request.form.get("name")
        email = request.form.get("email")
        if not email or len(email) > 254 or not auth.EMAIL.fullmatch(email):
            return redirect(url_for("user_update", user_id=user_id))
                



        phone = request.form.get("phone") or None

        if phone:
            existing_phone = get_user_by_phone(phone)
            if existing_phone and existing_phone[0] != user_id:
                return render_template(
                    "user_update.html",
                    user=user,
                    error="Phone number already exists"
                )
        password = request.form.get("password")

        if user[4] == "Security Field":
            role = request.form.get("role")
        else:
            role = user[4]

        existing_user = get_user_by_email(email)
        if existing_user and existing_user[0] != user_id:
            return render_template(
                "user_update.html",
                user=user,
                error="Email already exists"
            )

        if password and not auth.strong_password(password):
            return render_template('user_update.html', user=user, error=auth.PASSWORD_HELP), 400
        if not update_user(user_id, name, email, phone, role, password):
            return render_template('user_update.html', user=user, error='Account cannot be updated.'), 400

        return render_template(
            "user_update.html",
            user=get_user_by_id(user_id),
            success="User updated successfully"
        )




    @app.post("/user_delete/<int:user_id>")
    def user_delete(user_id):
        if not is_login() or not is_admin():
            return redirect(url_for("login"))

        delete_user(user_id)
        return redirect(url_for("users_list"))
    
    
    @app.route("/update_password", methods=["GET", "POST"])
    def update_password_route():

        if not is_login():
            return redirect(url_for("login"))

        if request.method == "GET":
            return render_template("update_password.html")

        old_password = request.form.get("old_password")

        password = request.form.get("password")

        re_password = request.form.get("re_password")

        user_id = get_user_id()

        user = get_user_by_id(user_id)

        if not user or not auth.matches(user[3], old_password):

            return render_template(
                "update_password.html",
                error="Current password is incorrect"
            )

        if password != re_password:

            return render_template(
                "update_password.html",
                error="Password not match"
            )

        if not auth.strong_password(password):
            return render_template("update_password.html", error=auth.PASSWORD_HELP), 400
        if not update_password(user_id, password, user[3]):
            return redirect(url_for("login"))
        logout()
        flash('Password updated. Sign in with your new password.', 'success')
        return redirect(url_for('choose_user'))
    
    @app.route("/update_profile", methods=["GET", "POST"])
    def update_profile_route():

        if not is_login():
            return redirect(url_for("login"))

        user_id = get_user_id()
        user = get_user_by_id(user_id)

        if request.method == "GET":
            return render_template("update_profile.html", user=user)

        data = {}

        if is_operator():

            phone = request.form.get("phone") or None

            if phone:

                existing_phone = get_user_by_phone(phone)

                if existing_phone and existing_phone[0] != user_id:

                    return render_template(
                        "update_profile.html",
                        user=user,
                        error="Phone number already exists"
                    )

            update_profile(user_id, {"phone": phone})

            return render_template(
                "update_profile.html",
                user=get_user_by_id(user_id),
                success="Profile updated successfully"
            )



        name = request.form.get("name")
        if name is not None:
            data["name"] = name.strip()

        email = request.form.get("email")
        if email is not None:
            email = email.strip()

            if not email or len(email) > 254 or not auth.EMAIL.fullmatch(email):
                return render_template(
                    "update_profile.html",
                    user=user,
                    error="Enter an email address with .eyecept immediately before the @ sign."
                )

            existing_user = get_user_by_email(email)
            if existing_user and existing_user[0] != user_id:
                return render_template(
                    "update_profile.html",
                    user=user,
                    error="Email already exists"
                )



            existing_user = get_user_by_email(email)

            if existing_user and existing_user[0] != user_id:
                return render_template(
                    "update_profile.html",
                    user=user,
                    error="Email already exists"
                )

            data["email"] = email

            data["email"] = email

        
        phone = request.form.get("phone")
        if phone is not None:
            phone = phone.strip()
            data["phone"] = phone if phone else None

        if phone:
            existing_phone = get_user_by_phone(phone)
            if existing_phone and existing_phone[0] != user_id:
                return render_template(
                    "update_profile.html",
                    user=user,
                    error="Phone number already exists"
                )    

        try:
            if data:
                update_profile(user_id, data)

            updated_user = get_user_by_id(user_id)

            g.pop('principal', None)
            if not is_login():
                logout()
                flash('Profile updated. Sign in with your updated email.', 'success')
                return redirect(url_for('choose_user'))

            return render_template(
                "update_profile.html",
                user=updated_user,
                success="Profile updated successfully"
            )

        except Exception as e:
            app.logger.warning("Profile update failed")
            return render_template(
                "update_profile.html",
                user=user,
                error="Phone number or email already exists"
            )






    @app.route("/forgot_password", methods=["GET", "POST"])
    def forgot_password():
        if request.method == "GET":
            return render_template("forgot_password.html")
        email = (request.form.get('email') or '').strip()[:254]
        flow = secrets.token_urlsafe(32)
        email_key = auth.keyed(app.secret_key, 'recovery_email', email)
        allowed = auth.allow_attempt(app.secret_key, 'reset', request.remote_addr or '', email, (20, 1), 60)
        if allowed or session.get('reset_email') != email_key:
            session['reset_flow'] = flow
            session['reset_email'] = email_key
            session.pop('reset_grant', None)
        valid = bool(auth.EMAIL.fullmatch(email) or auth.EMAIL.fullmatch(email.lower()))
        user = get_user_for_recovery(email) if allowed and valid else None
        # Server log only (the page always shows the same answer): why a code was or was not e-mailed, never the address.
        outcome = ('rate limited (one request per address per minute)' if not allowed else
                   'address format not accepted' if not valid else 'no account with this address' if not user else None)
        if user and not mail_slots.acquire(blocking=False):
            outcome = 'not sent: two reset e-mails are already being sent'
            user = None
        if outcome:
            print(f'[RESET] code not e-mailed: {outcome}', flush=True)
        if user:
            email = user[2]   # the account's stored address (the same mailbox when only letter case differs)
            try:
                code = auth.start_recovery(app.secret_key, flow, user[0], email)
                print(f'[RESET] code e-mail queued for account {user[0]}' if code else '[RESET] code not e-mailed: account changed',
                      flush=True)

                def deliver():
                    try:
                        if code is not None:
                            send_email(email, code)
                    except Exception as exc:
                        # The transport and error type only (for example "smtp: SMTPAuthenticationError 535"):
                        # never the address, the code or a credential.
                        app.logger.warning('Password recovery email delivery failed: %s',
                                           str(exc)[:300] if type(exc).__name__ == 'DeliveryError'
                                           else type(exc).__name__)
                    finally:
                        mail_slots.release()

                threading.Thread(target=deliver, daemon=True).start()
            except Exception:
                mail_slots.release()
                raise
        return render_template('verify_code.html', success='If the account is eligible, a code will arrive by email.')

    @app.route('/verify_code', methods=['GET', 'POST'])
    def verify_code():
        if request.method == 'GET':
            return render_template('verify_code.html')
        grant = auth.verify_recovery(app.secret_key, session.get('reset_flow'), request.form.get('code'))
        if not grant:
            return render_template('verify_code.html', error='Invalid or expired code.'), 400
        session['reset_grant'] = grant
        return redirect(url_for('new_password'))

    @app.route('/new_password', methods=['GET', 'POST'])
    def new_password():
        flow, grant = session.get('reset_flow'), session.get('reset_grant')
        if not flow or not grant:
            return redirect(url_for('forgot_password'))
        if request.method == 'GET':
            return render_template('new_password.html')
        password = request.form.get('password')
        if password != request.form.get('re_password') or not auth.strong_password(password):
            return render_template('new_password.html', error=auth.PASSWORD_HELP), 400
        if not auth.finish_recovery(flow, grant, password):
            return redirect(url_for('forgot_password'))
        logout()
        flash('Password changed successfully', 'success')
        return redirect(url_for('choose_user'))

    # =========================
    # OPERATOR
    # =========================

    @app.route("/operator_monitoring")
    def operator_monitoring_default():

        if not is_login() or not is_operator():
            return redirect(url_for("login"))

        cameras = get_all_active_cameras()
        from camera import get_hand_debug_mode
        departure_rules = {c[0]: DepartureRule.from_settings(get_hand_debug_mode(c[0])) for c in cameras}

        return render_template(
            "operator_monitoring.html",
            cameras=cameras,
            departure_rules=departure_rules
        )




        
    # Debug configuration: operator-only, local MP4 replay, never sends SMS.
    @app.route('/hand_debug_config/<int:camera_id>', methods=['POST'])
    def hand_debug_config(camera_id):
        if not is_login() or not is_operator():
            return {'error':'Operator authentication required'}, 403
        registered_camera = get_camera_by_id(camera_id)
        if not registered_camera:
            return {'error':'Camera not found'},404
        import camera as camera_module
        from hand_detectors import HAND_MODES, PINTO_MODES, SINGLE_PASS_MODES, check_mode_available
        try:
            departure_rule = DepartureRule.from_settings(request.form)
        except ValueError as exc:
            return {'error': str(exc)}, 400
        model = request.form.get('hand_model', profile.HAND if profile.production() else 'mediapipe')
        mode = request.form.get('source_mode','live')
        reid_mode = request.form.get('reid_mode', profile.REID if profile.production() else 'legacy')
        try:
            profile.validate_selection(model, reid_mode)
        except ValueError as exc:
            return {'error': str(exc)}, 400
        # Estimated hand locations (H~) are display-only and OFF unless explicitly enabled.
        estimated_hands = request.form.get('estimated_hands', '0').lower() in ('1', 'true', 'on', 'yes')
        # Person debug overlay (per-person internal state on the cards) and head-direction arrows; OFF by default.
        person_debug = request.form.get('person_debug', '0').lower() in ('1', 'true', 'on', 'yes')
        head_arrows = request.form.get('head_arrows', '0').lower() in ('1', 'true', 'on', 'yes')
        if reid_mode not in ('legacy', 'experiment_d', 'managed'):
            return {'error': 'Invalid ReID mode'}, 400
        if model not in HAND_MODES or mode not in ('live','mp4'):
            return {'error':'Invalid model or mode'},400
        session_id = request.form.get('session_id') or None
        if mode == 'mp4' and session_id is None:
            return {'error': 'Replay session is required'}, 400
        if session_id is not None and not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', session_id):
            return {'error': 'Invalid replay session'}, 400
        if mode == 'mp4' and not valid_replay(camera_id, session_id):
            return {'error': 'Replay session unavailable'}, 403
        if model in PINTO_MODES + SINGLE_PASS_MODES:
            # Load now so a missing or broken model is reported here; never fall back to another detector.
            try:
                check_mode_available(model)
            except Exception as exc:
                message = f'{HAND_MODES[model]["label"]} cannot load'
                if os.getenv('EYECEPT_ENV', 'local').lower() == 'local':
                    message += f': {exc}'
                return {'error': message}, 400
        if model in ('yolo', 'yolo_observe', 'yolo_verified', 'yolo_binary_observe', 'yolo_hagrid_observe') and not os.path.isfile(camera_module.HAND_YOLO_WEIGHTS):
            return {'error':'Missing hand-trained .pt. Place it at hand_models/weights/hand_yolo.pt'},400
        if model in ('yolo_observe', 'yolo_verified'):
            verifier_weights = os.path.join(os.path.dirname(camera_module.__file__), 'hand_models', 'weights', 'model.pt')
            if not os.path.isfile(verifier_weights):
                return {'error': 'Missing hand verifier classifier hand_models/weights/model.pt'}, 400
        if model == 'yolo_binary_observe':
            binary_weights = os.path.join(os.path.dirname(camera_module.__file__), 'hand_models', 'weights', 'hand-detection-v2.pt')
            if not os.path.isfile(binary_weights):
                return {'error':'Missing binary verifier: hand_models/weights/hand-detection-v2.pt'}, 400
            try:
                from hand_verifier import _load_binary_verifier, _verifier_lock
                with _verifier_lock:
                    _load_binary_verifier()
            except Exception as exc:
                return {'error': 'Binary verifier cannot load'}, 400
        if model == 'yolo_hagrid_observe':
            if not os.path.isfile(camera_module.HAGRID_YOLOV10_WEIGHTS):
                return {'error': 'Missing HaGRID hand detector: hand_models/weights/YOLOv10n_hands.pt'}, 400
            try:
                from hagrid_verifier import load_hagrid_model
                load_hagrid_model(camera_module.HAGRID_YOLOV10_WEIGHTS)
            except Exception as exc:
                return {'error': 'HaGRID model cannot load'}, 400
        if model == 'yolo11_pose' and not os.path.isfile(camera_module.HAND_YOLO11_POSE_WEIGHTS):
            return {'error':'Missing hand-pose .pt. Place at hand_models/weights/hand_yolo11_pose.pt'},400
        video_path=None
        original_filename=None
        if mode == 'mp4':
            if request.content_length and request.content_length > 1025*1024*1024:
                return {'error':'MP4 exceeds 1 GB'},413
            file=request.files.get('video')
            if file and file.filename:
                safe=secure_filename(file.filename)
                if not safe.lower().endswith('.mp4'):
                    return {'error':'Only .mp4 files supported'},400
                original_filename=file.filename
                upload_dir=os.path.join(os.path.dirname(camera_module.__file__), 'debug_uploads')
                os.makedirs(upload_dir,exist_ok=True)
                video_path=os.path.join(upload_dir,uuid.uuid4().hex+'.mp4')
                try:
                    copy_limited(file.stream, video_path, app.config.get('EYECEPT_UPLOAD_LIMIT', GIB))
                except UploadTooLarge as exc:
                    return {'error': str(exc)}, 413
                except OSError:
                    return {'error': 'Could not store the upload'}, 503
                try:
                    probe_mp4(video_path)
                except (OSError, ValueError):
                    Path(video_path).unlink(missing_ok=True)
                    return {'error': 'Cannot read this MP4 within the replay limits'}, 400
            else:
                previous=camera_module.get_hand_debug_mode(camera_id, session_id=session_id)
                video_path=previous.get('video')
                original_filename=previous.get('original_filename')
                if not video_path or not os.path.isfile(video_path):
                    return {'error':'Choose an MP4 first'},400
        live_paused = False
        if mode == 'mp4':
            camera_module.set_hand_debug_mode(camera_id, model, video_path, session_id=session_id,
                                              original_filename=original_filename, reid_mode=reid_mode,
                                              estimated_hands=estimated_hands, person_debug=person_debug,
                                              head_arrows=head_arrows, departure_rule=departure_rule)
            # Live monitoring keeps running during a replay unless the operator chose to pause it.
            if request.form.get('pause_live', '0').lower() in ('1', 'true', 'on', 'yes'):
                try:
                    camera_module.live_stream_hub.pause(camera_id)
                except TimeoutError as exc:
                    return {'error': str(exc)}, 409
                live_paused = True
        else:
            if session_id is not None and valid_replay(camera_id, session_id):
                camera_module.stop_camera_stream(camera_id, replay=True, session_id=session_id)
            def update_live_config():
                camera = get_camera_by_id(camera_id)
                if not camera or camera[5] != 1:
                    return 'Camera is disabled or was removed'
                try:
                    live_source(camera[2], camera[3])
                except ValueError:
                    return 'Update the camera type and source in Camera Management'
                camera_module.live_stream_hub.stop(camera_id)
                camera_module.set_hand_debug_mode(camera_id, model, None, reid_mode=reid_mode,
                                                  estimated_hands=estimated_hands, person_debug=person_debug,
                                                  head_arrows=head_arrows, departure_rule=departure_rule)
                # Applying live settings is an explicit start. As before, the page's stream request
                # that follows starts the worker; from then on it runs whether or not anyone watches.
                camera_module.live_stream_hub.activate(camera_id)
            try:
                problem = camera_module.live_stream_hub.configure(camera_id, update_live_config)
            except TimeoutError as exc:
                problem = str(exc)
            if problem:
                return {'error': problem}, 409
        response = {'status':'ok','hand_model':model,'reid_mode':reid_mode,'source_mode':mode,
                    'estimated_hands':estimated_hands, 'person_debug': person_debug, 'head_arrows': head_arrows,
                    **departure_rule.settings()}
        if live_paused:
            response['live_monitoring'] = 'paused'
        return response

    @app.route('/hand_debug_results/<int:camera_id>')
    def hand_debug_results(camera_id):
        if not is_login() or not is_operator():
            return {'error': 'Operator authentication required'}, 403
        if not get_camera_by_id(camera_id):
            return {'error': 'Camera not found'}, 404
        import camera as camera_module
        base = os.path.join(os.path.dirname(camera_module.__file__), 'debug_reports')
        root = os.path.join(base, 'annotated_videos')
        from batch_processing import snapshot as batch_snapshot
        batch_outputs = {}
        for batch in batch_snapshot():
            for video in batch['videos']:
                for attempt in video.get('attempts', []):
                    if attempt.get('output_video'):
                        batch_outputs[os.path.normcase(os.path.abspath(attempt['output_video']))] = attempt['status']
                if video.get('output_video'):
                    batch_outputs[os.path.normcase(os.path.abspath(video['output_video']))] = video['status']
        results = []
        grants, viewer = recording_grants(), get_user_id()
        for bucket in ('legacy', 'old', 'new'):
            video_dir = root if bucket == 'legacy' else os.path.join(root, 'videos', bucket)
            metadata_dir = root if bucket == 'legacy' else os.path.join(root, 'metadata', bucket)
            if not os.path.isdir(video_dir):
                continue
            for filename in os.listdir(video_dir):
                if filename.lower().endswith('.mp4'):
                    path = os.path.join(video_dir, filename)
                    if regular_under(root, path) and recording_visible(grants, bucket, filename, camera_id, viewer):
                        metadata_name = os.path.splitext(filename)[0] + '.jsonl'
                        metadata_path = os.path.join(metadata_dir, metadata_name)
                        if bucket == 'new' and regular_under(root, metadata_path):
                            try:
                                import json
                                with open(metadata_path, encoding='utf-8') as f:
                                    first = json.loads(f.readline(65536))
                                if int(first.get('camera_id', camera_id)) != camera_id:
                                    continue
                            except (OSError, ValueError, TypeError, AttributeError):
                                pass
                        results.append({'filename': filename, 'bucket': bucket, 'bytes': os.path.getsize(path),
                            'batch_status': batch_outputs.get(os.path.normcase(os.path.abspath(path))),
                            'modified': os.path.getmtime(path),
                            'url': url_for('download_hand_debug_video', camera_id=camera_id, filename=filename, bucket=bucket),
                            'play_url': url_for('download_hand_debug_video', camera_id=camera_id, filename=filename, bucket=bucket, inline=1),
                            'metadata_url': url_for('download_hand_debug_metadata', camera_id=camera_id, filename=metadata_name, bucket=bucket)
                                            if regular_under(root, metadata_path) else None})
        results.sort(key=lambda x: x['modified'], reverse=True)
        return {'videos': results}

    def recording_path(camera_id, filename, kind):
        import camera as camera_module
        bucket = request.args.get('bucket', 'legacy')
        extension = '.mp4' if kind == 'videos' else '.jsonl'
        if (bucket not in ('legacy', 'old', 'new') or not filename.lower().endswith(extension)
                or filename in ('.', '..') or re.search(r'[<>:"/\\|?*\x00-\x1f]', filename)):
            return None
        root = os.path.join(os.path.dirname(camera_module.__file__), 'debug_reports', 'annotated_videos')
        directory = root if bucket == 'legacy' else os.path.join(root, kind, bucket)
        path = os.path.join(directory, filename)
        if os.path.commonpath((os.path.realpath(directory), os.path.realpath(path))) != os.path.realpath(directory):
            return None
        if (not regular_under(root, path) or not recording_visible(recording_grants(), bucket, filename,
                                                                 camera_id, get_user_id())):
            return None
        return path

    @app.route('/hand_debug_video/<int:camera_id>/<filename>')
    def download_hand_debug_video(camera_id, filename):
        if not is_login() or not is_operator():
            return {'error': 'Operator authentication required'}, 403
        if not get_camera_by_id(camera_id):
            return {'error': 'Camera not found'}, 404
        path = recording_path(camera_id, filename, 'videos')
        if path is None:
            return {'error': 'Invalid video name'}, 400
        if not os.path.isfile(path):
            return {'error': 'Video unavailable'}, 404
        try:
            return send_media(path, as_attachment=request.args.get('inline') != '1', download_name=filename,
                              mimetype='video/mp4', evidence=False)
        except media_crypto.MediaCryptoError as exc:
            status, message = media_problem(exc)
            app.logger.warning('Recording %s not delivered: %s', filename, exc.__class__.__name__)
            return {'error': message}, status

    @app.route('/hand_debug_metadata/<int:camera_id>/<filename>')
    def download_hand_debug_metadata(camera_id, filename):
        if not is_login() or not is_operator():
            return {'error': 'Operator authentication required'}, 403
        if not get_camera_by_id(camera_id):
            return {'error': 'Camera not found'}, 404
        path = recording_path(camera_id, filename, 'metadata')
        if path is None:
            return {'error': 'Invalid metadata name'}, 400
        if not os.path.isfile(path):
            return {'error': 'Metadata unavailable'}, 404
        return send_file(path, as_attachment=True, download_name=filename, mimetype='application/x-ndjson')

    @app.route("/video_feed/<int:camera_id>")
    def video_feed(camera_id):
        if not is_login() or not (is_operator() or is_admin()):
            return 'Camera access requires an operator or admin session', 403
        camera = get_camera_by_id(camera_id)
        if not camera:
            return 'Camera not found', 404

        import camera as camera_module
        source_mode = request.args.get('source_mode')
        session_id = request.args.get('session_id') or None
        if source_mode == 'mp4' and session_id is None:
            return 'Replay session is required', 400
        if session_id is not None and not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', session_id):
            return 'Invalid replay session', 400
        if source_mode == 'mp4':
            if not valid_replay(camera_id, session_id):
                return {'error': 'Replay session unavailable'}, 403
            debug_config = camera_module.claim_replay_stream(camera_id, session_id)
            if debug_config is None:
                return 'Replay is not configured', 400
            owner = get_user_id()
            debug_config['monitoring_replay_alerts'] = True
            debug_config['save_processed_mp4'] = os.getenv('SAVE_PROCESSED_MP4', '1') == '1'
            debug_config['recording_callback'] = lambda video, metadata: register_recording(video, camera_id, owner)
            stream = generate_frames(debug_config['video'], camera_id, debug_config_override=debug_config)
        else:
            if camera[5] != 1:
                return 'Camera is disabled', 409
            try:
                live_source(camera[2], camera[3])
            except ValueError:
                return 'Update the camera type and source in Camera Management', 400
            # Viewing never starts inference: only a camera an operator started is streamed.
            if camera_module.live_stream_hub.monitoring(camera_id) != 'active':
                return 'Live monitoring is stopped for this camera. Press Start to monitor it.', 409
            stream = camera_module.live_stream_hub.subscribe(
                camera_id, resolve=live_worker_resolver(camera_id), require_active=True)
        return Response(
            stream,
            mimetype='multipart/x-mixed-replace; boundary=frame'
        )


    @app.route("/start_camera/<int:camera_id>", methods=["POST"])
    def start_camera(camera_id):
        """Explicitly start live monitoring; the worker keeps running when the operator leaves the page."""
        if not is_login() or not is_operator():
            return {'error': 'Operator authentication required'}, 403
        import camera as camera_module

        def start():
            saved = get_camera_by_id(camera_id)
            if not saved:
                return {'error': 'Camera unavailable'}, 404
            if saved[5] != 1:
                return {'error': 'Camera is disabled'}, 409
            try:
                live_source(saved[2], saved[3])
            except ValueError:
                return {'error': 'Update the camera type and source in Camera Management'}, 400
            camera_module.live_stream_hub.activate(camera_id, live_worker_resolver(camera_id))
            return {'status': 'active', 'monitoring': 'active'}

        try:
            return camera_module.live_stream_hub.configure(camera_id, start)
        except TimeoutError as exc:
            return {'error': str(exc)}, 409


    @app.route("/pause_camera/<int:camera_id>", methods=["POST"])
    def pause_camera(camera_id):
        if not is_login() or not is_operator():
            return {'error': 'Operator authentication required'}, 403
        if not get_camera_by_id(camera_id):
            return {'error': 'Camera unavailable'}, 404
        import camera as camera_module
        if request.args.get('source_mode') == 'mp4':
            session_id = request.args.get('session_id') or None
            if session_id is None:
                return {'error': 'Replay session is required'}, 400
            if session_id is not None and not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', session_id):
                return {'error': 'Invalid replay session'}, 400
            if not valid_replay(camera_id, session_id):
                return {'error': 'Replay session unavailable'}, 403
            stop_camera_stream(camera_id, replay=True, session_id=session_id)
        else:
            try:
                # Persisted on the server: refreshes, other tabs and status polls cannot restart it.
                camera_module.live_stream_hub.pause(camera_id)
            except TimeoutError as exc:
                return {'error': str(exc)}, 409

        return {"status": "paused"}

    @app.route("/operator_alerts")
    def operator_alerts():
        if not is_login() or not is_operator():
            return redirect(url_for("login"))

        alerts = get_alerts()
        

        return render_template("operator_alerts.html", alerts=alerts, operator_id=get_user_id())

    # =========================
    # FIELD
    # =========================

    @app.route("/field_alerts")
    def field_alerts():
        if not is_login() or not is_field():
            return redirect(url_for("login"))

        return render_template("operator_alerts.html", alerts=get_alerts())

    # =========================
    # PASSWORD RESET
    # =========================

    from camera import (
    generate_frames,
    set_roi,
    stop_camera_stream
)
    from flask import render_template, request, redirect, url_for, Response, jsonify
    @app.post('/set_roi')
    @app.post('/reset_roi')
    def change_roi():
        if not is_login() or not is_operator():
            return {'error': 'Operator authentication required'}, 403
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return {'error': 'Expected a camera and ROI settings'}, 400
        value = data.get('camera_id')
        if not re.fullmatch(r'[1-9][0-9]{0,17}', str(value)):
            return {'error': 'Invalid camera'}, 400
        camera_id = int(value)
        registered = get_camera_by_id(camera_id)
        if not registered:
            return {'error': 'Camera unavailable'}, 404
        if registered[5] != 1:
            return {'error': 'Camera is disabled'}, 409
        mode = data.get('source_mode', 'live')
        if mode not in ('live', 'mp4'):
            return {'error': 'Unknown source mode'}, 400
        replay = mode == 'mp4'
        handle = data.get('session_id') if replay else None
        if replay and not valid_replay(camera_id, handle):
            return {'error': 'Replay session unavailable'}, 403
        setting = request.path == '/set_roi'
        if setting:
            coords = [data.get(key) for key in ('x1', 'y1', 'x2', 'y2')]
            if (any(type(v) is not int for v in coords) or
                    not (0 <= coords[0] < coords[2] <= 480 and 0 <= coords[1] < coords[3] <= 270)):
                return {'error': 'Choose a rectangle within the ROI editor'}, 400
            set_roi(*coords, camera_id, replay=replay, session_id=handle)
        else:
            import camera
            camera.reset_roi(camera_id, replay=replay, session_id=handle)
        with closing(get_connection()) as conn, conn:
            auth.event(conn, 'roi_set' if setting else 'roi_reset', get_user_id(), camera_id)
        return {'status': 'ok'}

    def private_evidence(response):
        response.headers['Cache-Control'] = 'private, no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response

    def clip_problem(delivery, message, status):
        body = render_template('alert_clip.html', problem=message) if delivery == 'page' else {'error': message}
        return private_evidence(app.make_response((body, status)))

    def evidence_refused(exc, kind, record_id, delivery):
        """Report a key, integrity or policy failure safely; integrity failures are written to the audit log."""
        status, message = media_problem(exc)
        app.logger.warning('Evidence %s of record %s not delivered: %s', kind, record_id, exc.__class__.__name__)
        if isinstance(exc, (media_crypto.MediaIntegrityError, media_crypto.MediaFormatError)):
            with closing(get_connection()) as conn, conn:
                auth.event(conn, 'evidence_integrity_failure', get_user_id(), record_id)
        if delivery:
            return clip_problem(delivery, message, status)
        return private_evidence(app.make_response(({'error': message}, status)))

    def serve_evidence(kind, *, alert_id=None, filename=None, delivery=None):
        if not is_login() or not (is_operator() or is_admin() or is_field()):
            if delivery:
                return clip_problem(delivery, 'Sign in with an account that can access evidence.', 403)
            return {'error': 'Authentication required'}, 403
        with closing(get_connection()) as conn, conn:
            found = find_evidence(conn, app.root_path, kind, alert_id=alert_id, filename=filename, field=is_field())
            if not found:
                if delivery:
                    return clip_problem(delivery, 'Clip unavailable. If the alert just appeared, try again after recording finishes.', 404)
                return {'error': 'Evidence unavailable'}, 404
            record_id, path = found
            if kind == 'snapshot':
                try:
                    response = send_media(path)
                except media_crypto.MediaCryptoError as exc:
                    return evidence_refused(exc, kind, record_id, delivery)
                auth.event(conn, 'view_snapshot', get_user_id(), record_id)
                return private_evidence(response)
            if delivery != 'media':
                camera_name, timestamp = clip_details(conn, record_id, path)

        try:
            playable = browser_clip(path)
        except media_crypto.MediaCryptoError as exc:
            return evidence_refused(exc, kind, record_id, delivery)
        except ClipError as exc:
            return clip_problem(delivery, str(exc), 422)
        except ClipToolError:
            app.logger.exception('Could not prepare alert clip %s', path)
            return clip_problem(delivery, 'The server could not prepare this clip. Contact your administrator if the issue persists.', 503)

        recovered = playable != path and playable.name.endswith('.recovered.mp4')
        if delivery == 'page':
            endpoint = 'alert_clip' if alert_id is not None else 'get_clip'
            params = {'alert_id': alert_id} if alert_id is not None else {'filename': filename}
            return private_evidence(app.make_response(render_template('alert_clip.html',
                alert_id=record_id, camera_name=camera_name, timestamp=timestamp, recovered=recovered,
                media_url=url_for(endpoint, delivery='media', **params),
                download_url=url_for(endpoint, delivery='download', **params))))

        download = delivery == 'download'
        name = None
        if download:
            label = f'alert-{record_id}' if record_id is not None else 'appearance'
            camera = re.sub(r'[^\w.-]+', '_', camera_name)[:80].strip('._-') or 'camera'
            date = secure_filename(timestamp.replace(' ', '_').replace(':', '-')) if timestamp else 'time-unavailable'
            suffix = '_recovered' if recovered else ''
            name = f'{label}_{camera}_{date}{suffix}.mp4'
        try:
            response = send_media(playable, mimetype='video/mp4', as_attachment=download,
                                  download_name=name or path.name)
        except media_crypto.MediaCryptoError as exc:
            return evidence_refused(exc, kind, record_id, delivery)
        with closing(get_connection()) as conn, conn:
            auth.event(conn, 'download_clip' if download else 'view_clip', get_user_id(), record_id)
        return private_evidence(response)

    @app.get('/alerts/<int:alert_id>/snapshot')
    def alert_snapshot(alert_id):
        return serve_evidence('snapshot', alert_id=alert_id)

    @app.get('/alerts/<int:alert_id>/clip/download', defaults={'delivery': 'download'})
    @app.get('/alerts/<int:alert_id>/clip/media', defaults={'delivery': 'media'})
    @app.get('/alerts/<int:alert_id>/clip', defaults={'delivery': 'page'})
    def alert_clip(alert_id, delivery):
        return serve_evidence('clip', alert_id=alert_id, delivery=delivery)

    @app.get('/snapshot/<filename>')
    def get_snapshot(filename):
        return serve_evidence('snapshot', filename=filename)

    @app.get('/clips/<filename>/download', defaults={'delivery': 'download'})
    @app.get('/clips/<filename>/media', defaults={'delivery': 'media'})
    @app.get('/clips/<filename>', defaults={'delivery': 'page'})
    def get_clip(filename, delivery):
        return serve_evidence('clip', filename=filename, delivery=delivery)

    @app.post('/false_positive')
    def false_positive():
        if not is_login() or not is_operator():
            return {'error': 'Operator authentication required'}, 403
        body = request.get_json(silent=True)
        value = body.get('alert_id') if isinstance(body, dict) else None
        if not re.fullmatch(r'[1-9][0-9]{0,18}', str(value)) or int(value) >= 2**63:
            return {'error': 'Invalid alert'}, 400
        if not mark_false_positive(int(value), get_user_id()):
            return {'error': 'Active alert unavailable'}, 404
        return {'status': 'ok'}

    @app.route("/cameras_list")
    def cameras_list():

        if not is_login() or not is_admin():
            return redirect(url_for("login"))

        cameras = get_all_cameras()

        return render_template(
            "cameras_list.html",
            cameras=cameras
        )    
        
    @app.route("/camera_add", methods=["GET", "POST"])
    def camera_add():

        if not is_login() or not is_admin():
            return redirect(url_for("login"))

        if request.method == "GET":
            return render_template("camera_add.html")

        try:
            name, source, camera_type, pending = camera_settings(request.form)
        except ValueError as exc:
            return render_template("camera_add.html", error=str(exc)), 400

        with camera_registration_lock:
            conflict = camera_conflict(name, source, camera_type) or (pending and browser_camera.conflict(pending))
            if conflict:
                return render_template("camera_add.html", error=conflict), 409
            if pending:
                browser_camera.save(pending)
            create_camera(name=name, source=source, camera_type=camera_type)

        return browser_camera.remember(make_response(render_template(
            "camera_add.html",
            success="Camera added successfully"
        )), pending)        
        
    @app.route("/camera_update/<int:camera_id>", methods=["GET", "POST"])
    def camera_update(camera_id):

        if not is_login() or not is_admin():
            return redirect(url_for("login"))

        camera = get_camera_by_id(camera_id)

        if not camera:
            return redirect(url_for("cameras_list"))

        if request.method == "GET":
            return render_template(
                "camera_update.html",
                camera=camera
            )

        try:
            name, source, camera_type, pending = camera_settings(request.form, camera)
            requested_active = request.form.get('is_active')
            if requested_active not in (None, '0', '1'):
                raise ValueError('Choose Active or Disabled.')
        except ValueError as exc:
            return render_template("camera_update.html", camera=camera, error=str(exc)), 400

        from camera import live_stream_hub

        def save_settings():
            saved = get_camera_by_id(camera_id)
            if not saved:
                return 'Camera was removed'
            is_active = int(requested_active) if requested_active is not None else int(saved[5] == 1)
            changed = (source, camera_type, is_active) != (saved[2], saved[3], saved[5])
            was_monitoring = live_stream_hub.monitoring(camera_id) == 'active'
            with camera_registration_lock:
                conflict = (camera_conflict(name, source, camera_type, camera_id)
                            or (pending and browser_camera.conflict(pending, camera_id)))
                if conflict:
                    return conflict
                if pending:
                    browser_camera.save(pending)
                if not is_active:
                    # A disabled camera keeps no worker and is not restarted when it is enabled again.
                    live_stream_hub.forget(camera_id)
                elif changed:
                    live_stream_hub.stop(camera_id)
                update_camera(camera_id, name=name, source=source, camera_type=camera_type,
                              is_active=is_active)
                browser_camera.prune()
            if is_active and changed and was_monitoring:
                # A camera an operator is monitoring continues with its new source.
                live_stream_hub.activate(camera_id, live_worker_resolver(camera_id))

        try:
            problem = live_stream_hub.configure(camera_id, save_settings)
        except TimeoutError as exc:
            problem = str(exc)
        if problem:
            return render_template("camera_update.html", camera=camera, error=problem), 409

        return browser_camera.remember(make_response(render_template(
            "camera_update.html",
            camera=get_camera_by_id(camera_id),
            success="Camera updated successfully"
        )), pending)        
        
        
    @app.post("/camera_delete/<int:camera_id>")
    def camera_delete(camera_id):

        if not is_login() or not is_admin():
            return redirect(url_for("login"))

        from camera import live_stream_hub

        def remove_camera():
            live_stream_hub.forget(camera_id)
            with camera_registration_lock:
                delete_camera(camera_id)
                browser_camera.prune()

        try:
            live_stream_hub.configure(camera_id, remove_camera)
        except TimeoutError as exc:
            return str(exc), 409

        return redirect(url_for("cameras_list"))        
    


    @app.route("/camera_status/<int:camera_id>")
    def camera_status(camera_id):
        if not is_login() or not (is_admin() or is_operator()):
            return {'status': 'forbidden'}, 403
        from camera import live_capture_status, live_stream_hub

        def observe():
            saved = get_camera_by_id(camera_id)
            if not saved:
                return {'status': 'fail'}, 404
            # Reported only; a status request never starts or stops monitoring.
            monitoring = live_stream_hub.monitoring(camera_id)
            if saved[5] != 1:
                return {'status': 'disabled', 'monitoring': monitoring}
            try:
                source = live_source(saved[2], saved[3])
            except ValueError:
                return {'status': 'invalid', 'monitoring': monitoring}
            if live_stream_hub.is_running(camera_id):
                status = live_capture_status(camera_id)
            elif request.args.get('probe') == '0':
                status = 'offline' if saved[4] == 'offline' else 'checking'
            else:
                status = 'online' if probe_live_camera(source) else 'offline'
                record_camera_health(camera_id, saved[2], saved[3], status)
            # A GPU initialization or execution failure that stopped this camera's AI pipeline (NVIDIA modes).
            import execution_backends
            return {'status': {'online': 'ok', 'offline': 'fail'}.get(status, status), 'monitoring': monitoring,
                    'gpu_failure': execution_backends.camera_failure(camera_id)}

        return live_stream_hub.configure(camera_id, observe)

    @app.route('/sms_status/<int:alert_id>')
    def sms_status(alert_id):
        """What happened to the SMS of one Level 3 alert (shown to the operator in the alert pop-up)."""
        if not is_login() or not (is_operator() or is_admin()):
            return {'status': 'forbidden'}, 403
        alert = get_alert(alert_id)
        if not alert:
            return {'status': 'fail'}, 404
        from model.query import sms_delivery_summary
        summary = sms_delivery_summary(alert_id)
        summary['level'] = alert[1]
        return summary

    @app.route('/api/execution_backends')
    def execution_backends_report():
        """Execution mode and the backend each loaded model actually uses (with GPU evidence or failures)."""
        if not is_login() or not (is_admin() or is_operator()):
            return {'status': 'forbidden'}, 403
        import execution_backends
        report = {'execution_mode': execution_backends.execution_mode(), 'models': execution_backends.snapshot()}
        if request.args.get('system') == '1':
            report['system'] = execution_backends.system_report()
        return report



    @app.route("/latest_alert")
    def latest_alert():

        if not is_login():
            return {"status": "fail"}

        if 'after' in request.args:
            cursor = request.args.get('after', type=int)
            if cursor is None or cursor < 0:
                return {'error':'Invalid alert cursor'}, 400
            return {'alerts': [dict(id=a[0], level=a[1], threat_level=a[2], snapshot=url_for('alert_snapshot', alert_id=a[0]) if a[3] else '', reason=a[4])
                               for a in warning_alerts_after(cursor)]}
        alert = get_latest_alert()

        if not alert:
            return {"status": "empty"}

        return {
            "status": "ok",
            "id": alert[0],
            "level": alert[1],
            "threat_level": alert[2],
            "snapshot": url_for("alert_snapshot", alert_id=alert[0]) if alert[5] else "",
            "reason": alert[7]
        }
