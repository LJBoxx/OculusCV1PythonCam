#!/usr/bin/env python3

import sys
import time
import threading
import argparse
import struct
import numpy as np
import cv2
import usb1

# Config
VID = 0x2833
PID = 0x0211
FRAME_W = 1280
FRAME_H = 960
FRAME_SIZE = FRAME_W * FRAME_H

ISO_ENDPOINT = 0x81
DATA_INTERFACE = 1
ALT_SETTING = 2

NUM_TRANSFERS = 7
PACKETS_PER_TRANSFER = 24
PACKET_SIZE = 16384
TIMEOUT_MS = 5000

# Globals
running = True
frame_queue = []
frame_lock = threading.Lock()
stats = {'frames': 0, 'packets': 0}

# Settings
settings = {
    'gain': 64,
    'exposure': 400,
    'brightness': 1.0,
    'undistort': False,
    'ae_enable': False,
    'auto_ag_en': False,
    'auto_dg_en': False,
    'min_ana_gain': 0  # 0-3 (bits 5-6)
}
settings_lock = threading.Lock()
settings_changed = False

# Calibration
calibration = {
    'map1': None,
    'map2': None
}

# ESP770U Controller
class ESP770U:
    def __init__(self, handle):
        self.handle = handle
        self.ext_unit = 4
    
    def _uvc_set_get(self, selector, data):
        wValue = (selector << 8)
        wIndex = (self.ext_unit << 8)
        self.handle.controlWrite(0x21, 0x01, wValue, wIndex, data, timeout=1000)
        result = self.handle.controlRead(0xA1, 0x81, wValue, wIndex, len(data), timeout=1000)
        return bytearray(result)
    
    def read_register(self, addr):
        cmd = bytearray([0x82, (addr >> 8) & 0xFF, addr & 0xFF, 0x00])
        resp = self._uvc_set_get(3, cmd)
        return resp[1]
    
    def write_register(self, addr, value):
        cmd = bytearray([0x02, (addr >> 8) & 0xFF, addr & 0xFF, value & 0xFF])
        self._uvc_set_get(3, cmd)
    
    def read_i2c(self, dev_addr, reg_addr):
        cmd = bytearray([0x86, dev_addr, (reg_addr >> 8) & 0xFF, reg_addr & 0xFF, 0x00, 0x00])
        resp = self._uvc_set_get(2, cmd)
        return (resp[2] << 8) | resp[1]
    
    def write_i2c(self, dev_addr, reg_addr, value):
        cmd = bytearray([
            0x06, dev_addr,
            (reg_addr >> 8) & 0xFF, reg_addr & 0xFF,
            (value >> 8) & 0xFF, value & 0xFF
        ])
        self._uvc_set_get(2, cmd)
    
    def read_memory(self, address, length):
        counter = self.handle.controlRead(0xA1, 0x81, (10 << 8), (self.ext_unit << 8), 1)[0]
        command = bytearray([
            counter, 0x41, 0x03, 0x01, 0x00,
            (address >> 16) & 0xFF, (address >> 8) & 0xFF, address & 0xFF,
            (length >> 8) & 0xFF, length & 0xFF,
            0, 0, 0, 0, 0, 0
        ])
        self.handle.controlWrite(0x21, 0x01, (11 << 8), (self.ext_unit << 8), command, timeout=1000)
        result = self.handle.controlRead(0xA1, 0x81, (12 << 8), (self.ext_unit << 8), length, timeout=1000)
        self.handle.controlWrite(0x21, 0x01, (10 << 8), (self.ext_unit << 8), bytes([counter]), timeout=1000)
        return bytes(result)
    
    def init(self):
        val = self.read_register(0xf05a)
        self.write_register(0xf05a, 0x01)
        val = self.read_register(0xf018)
        self.write_register(0xf018, 0x0f)
        val = self.read_register(0xf017)
        self.write_register(0xf017, val | 0x01)
        self.write_register(0xf017, val & ~0x01)
        self.write_register(0xf018, 0x0e)

# AR0134 Sensor with Auto Exposure Control
class AR0134:
    I2C_ADDR = 0x20
    
    # AE Control Register (0x3100) Flags
    AE_CTRL_REG = 0x3100
    AE_ENABLE = 0x0001      # Auto exposure enable
    AUTO_AG_EN = 0x0002     # Auto analog gain enable
    AUTO_DG_EN = 0x0010     # Auto digital gain enable
    MIN_ANA_GAIN_MASK = 0x0060  # Minimum analog gain mask (bits 5-6)
    
    def __init__(self, controller):
        self.ctrl = controller
    
    def read(self, reg):
        return self.ctrl.read_i2c(self.I2C_ADDR, reg)
    
    def write(self, reg, val):
        self.ctrl.write_i2c(self.I2C_ADDR, reg, val)
    
    def init(self):
        time.sleep(0.1)
        ver = self.read(0x3000)
        rev = self.read(0x300e)
        if ver != 0x2406 or rev != 0x1300:
            raise RuntimeError(f"Unsupported sensor")
        edc = self.read(0x3064)
        self.write(0x3064, edc | 0x0180)
    
    def set_frame_timings(self, min_blank=True):
        self.write(0x3002, 0)
        self.write(0x3004, 0)
        self.write(0x3006, 959)
        self.write(0x3008, 1279)
        self.write(0x300c, 1280 + (108 if min_blank else 218))
        dt = self.read(0x30b0)
        if min_blank:
            dt |= 0x0400
        else:
            dt &= ~0x0400
        self.write(0x30b0, dt)
        self.write(0x300a, 960 + (23 if min_blank else 37))
    
    def set_gain(self, gain):
        gain = max(0, min(127, int(gain)))
        self.write(0x305e, gain)
        return gain
    
    def set_exposure(self, coarse, fine=0):
        coarse = max(1, min(3500, int(coarse)))
        fine = max(0, min(3500, int(fine)))
        self.write(0x3012, coarse)
        self.write(0x3014, fine)
    
    def set_sync(self, enable):
        reset = self.read(0x301a)
        reset &= ~0x0D04
        if enable:
            reset |= 0x0900
        else:
            reset |= 0x0004
        self.write(0x301a, reset)
    
    def get_ae_control(self):
        """Read current auto exposure control register value"""
        return self.read(self.AE_CTRL_REG)
    
    def set_ae_control(self, ae_enable=False, auto_ag_en=False, auto_dg_en=False, min_ana_gain=0):
        """
        Set auto exposure control flags
        
        Args:
            ae_enable: Enable auto exposure
            auto_ag_en: Enable auto analog gain
            auto_dg_en: Enable auto digital gain
            min_ana_gain: Minimum analog gain (0-3)
        """
        value = 0
        
        if ae_enable:
            value |= self.AE_ENABLE
        if auto_ag_en:
            value |= self.AUTO_AG_EN
        if auto_dg_en:
            value |= self.AUTO_DG_EN
        
        # Set minimum analog gain (bits 5-6)
        min_ana_gain = max(0, min(3, int(min_ana_gain)))
        value |= (min_ana_gain << 5) & self.MIN_ANA_GAIN_MASK
        
        self.write(self.AE_CTRL_REG, value)
        return value
    
    def get_current_exposure(self):
        """Read back current exposure value (useful when AE is active)"""
        coarse = self.read(0x3012)
        fine = self.read(0x3014)
        return coarse, fine
    
    def get_current_gain(self):
        """Read back current gain value (useful when auto gain is active)"""
        return self.read(0x305e)

# Calibration
def read_calibration(controller):
    global calibration
    
    try:
        cal_data = controller.read_memory(0x1D000, 128)
        
        fx = struct.unpack('<f', cal_data[0x30:0x34])[0]
        fy = fx
        cx = struct.unpack('<f', cal_data[0x34:0x38])[0]
        cy = struct.unpack('<f', cal_data[0x38:0x3C])[0]
        k1 = struct.unpack('<f', cal_data[0x48:0x4C])[0]
        k2 = struct.unpack('<f', cal_data[0x4C:0x50])[0]
        k3 = struct.unpack('<f', cal_data[0x50:0x54])[0]
        
        print(f"  Calibration: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
        print(f"  Distortion: k1={k1:.6f}, k2={k2:.6f}, k3={k3:.6f}")
        
        camera_matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        dist_coeffs = np.array([k1, k2, 0, 0, k3], dtype=np.float32)
        
        new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
            camera_matrix, dist_coeffs, (FRAME_W, FRAME_H), 1, (FRAME_W, FRAME_H)
        )
        
        map1, map2 = cv2.initUndistortRectifyMap(
            camera_matrix, dist_coeffs, None, new_camera_matrix,
            (FRAME_W, FRAME_H), cv2.CV_16SC2
        )
        
        calibration['map1'] = map1
        calibration['map2'] = map2
        
        print(f"  ✓ Calibration loaded")
        return True
    except Exception as e:
        print(f"  Warning: Could not read calibration: {e}")
        return False

# Frame Assembler
class FrameAssembler:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.buffer = bytearray()
        self.frame_id = None
    
    def process_packet(self, packet_data):
        global stats
        
        if len(packet_data) < 12:
            return None
        
        hdr_len = packet_data[0]
        flags = packet_data[1]
        
        if hdr_len != 12 or (flags & 0x40):
            return None
        
        fid = flags & 0x01
        
        if self.frame_id != fid:
            self.reset()
            self.frame_id = fid
        
        payload = packet_data[hdr_len:]
        self.buffer.extend(payload)
        stats['packets'] += 1
        
        if len(self.buffer) >= FRAME_SIZE:
            frame_data = bytes(self.buffer[:FRAME_SIZE])
            del self.buffer[:FRAME_SIZE]
            return frame_data
        
        return None

# Transfer Handler
class TransferHandler:
    def __init__(self):
        self.assembler = FrameAssembler()
    
    def callback(self, transfer):
        global running, frame_queue, frame_lock, stats
        
        if transfer.getStatus() == usb1.TRANSFER_COMPLETED:
            for pkt_status, data in transfer.iterISO():
                if pkt_status == usb1.TRANSFER_COMPLETED and len(data) > 0:
                    frame = self.assembler.process_packet(data)
                    
                    if frame is not None:
                        with frame_lock:
                            frame_queue.append(frame)
                            stats['frames'] += 1
                            if len(frame_queue) > 10:
                                frame_queue.pop(0)
        
        if running:
            try:
                transfer.submit()
            except:
                pass

# Display
def display_loop():
    global running, frame_queue, frame_lock, stats, settings_changed, calibration
    
    cv2.namedWindow('Oculus Rift CV1', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Oculus Rift CV1', 1280, 960)
    
    fps_timer = time.time()
    fps_count = 0
    fps_value = 0.0
    
    print("\nControls:")
    print("  q/ESC - Quit | s - Save | u - Undistort | +/- - Brightness")
    print("  g/G - Gain ±4 | e/E - Exposure ±20")
    print("  a - Toggle Auto Exposure | 1 - Toggle Auto Analog Gain | 2 - Toggle Auto Digital Gain")
    print()
    
    has_calibration = calibration['map1'] is not None
    
    while running:
        frame_data = None
        with frame_lock:
            if frame_queue:
                frame_data = frame_queue.pop(0)
        
        if frame_data is None:
            key = cv2.waitKey(10) & 0xFF
            if key == ord('q') or key == 27:
                running = False
                break
            continue
        
        try:
            # Reshape frame (make writable copy for raw feed)
            img = np.frombuffer(frame_data, dtype=np.uint8).reshape((FRAME_H, FRAME_W)).copy()
            
            with settings_lock:
                brightness = settings['brightness']
                gain_val = settings['gain']
                exposure_val = settings['exposure']
                undistort = settings['undistort']
                ae_enable = settings['ae_enable']
                auto_ag_en = settings['auto_ag_en']
                auto_dg_en = settings['auto_dg_en']
            
            # Undistort
            if undistort and has_calibration:
                img = cv2.remap(img, calibration['map1'], calibration['map2'], cv2.INTER_LINEAR)
            
            # Brightness
            if brightness != 1.0:
                img = np.clip(img.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
            
            img_clean = img.copy()
            # FPS
            fps_count += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                fps_value = fps_count / elapsed
                ae_status = "AE" if ae_enable else ""
                ag_status = "+AG" if auto_ag_en else ""
                dg_status = "+DG" if auto_dg_en else ""
                auto_status = f"{ae_status}{ag_status}{dg_status}" if ae_enable else "MANUAL"
                
                print(f"\rFPS: {fps_value:.1f} | Frames: {stats['frames']:5d} | "
                      f"G: {gain_val:3d} | E: {exposure_val:5d} | B: {brightness:.1f} | "
                      f"Mode: {auto_status:15s}  ", end='')
                sys.stdout.flush()
                fps_count = 0
                fps_timer = time.time()
            # Overlay
            cv2.putText(img, f"FPS: {fps_value:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2)
            
            ae_text = "AUTO" if ae_enable else "MANUAL"
            if ae_enable:
                flags = []
                if auto_ag_en:
                    flags.append("AG")
                if auto_dg_en:
                    flags.append("DG")
                if flags:
                    ae_text += f" ({'+'.join(flags)})"
            
            cv2.putText(img, f"{ae_text} | G:{gain_val} E:{exposure_val} B:{brightness:.1f}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2)
            
            if undistort:
                cv2.putText(img, "UNDISTORTED", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2)
            
            cv2.imshow('Oculus Rift CV1', img)
            
            # Keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                running = False
            elif key == ord('s'):
                filename = f'rift_{int(time.time())}.png'
                
                cv2.imwrite(filename, img_clean)  # Save clean version without overlay
                print(f"\nSaved: {filename}")
            elif key == ord('u') and has_calibration:
                with settings_lock:
                    settings['undistort'] = not settings['undistort']
            elif key == ord('a'):
                with settings_lock:
                    settings['ae_enable'] = not settings['ae_enable']
                    settings_changed = True
            elif key == ord('1'):
                with settings_lock:
                    settings['auto_ag_en'] = not settings['auto_ag_en']
                    settings_changed = True
            elif key == ord('2'):
                with settings_lock:
                    settings['auto_dg_en'] = not settings['auto_dg_en']
                    settings_changed = True
            elif key == ord('+') or key == ord('='):
                with settings_lock:
                    settings['brightness'] = min(3.0, settings['brightness'] + 0.1)
            elif key == ord('-') or key == ord('_'):
                with settings_lock:
                    settings['brightness'] = max(0.1, settings['brightness'] - 0.1)
            elif key == ord('g'):
                with settings_lock:
                    settings['gain'] = max(0, settings['gain'] - 4)
                    settings_changed = True
            elif key == ord('G'):
                with settings_lock:
                    settings['gain'] = min(127, settings['gain'] + 4)
                    settings_changed = True
            elif key == ord('e'):
                with settings_lock:
                    settings['exposure'] = max(1, settings['exposure'] - 20)
                    settings_changed = True
            elif key == ord('E'):
                with settings_lock:
                    settings['exposure'] = min(3500, settings['exposure'] + 20)
                    settings_changed = True
                    
        except Exception as e:
            print(f"\nDisplay error: {e}")
            import traceback
            traceback.print_exc()
    
    cv2.destroyAllWindows()

# Settings thread
def settings_update_thread(sensor):
    global running, settings_changed
    
    while running:
        if settings_changed:
            try:
                with settings_lock:
                    ae_enable = settings['ae_enable']
                    auto_ag_en = settings['auto_ag_en']
                    auto_dg_en = settings['auto_dg_en']
                    min_ana_gain = settings['min_ana_gain']
                    gain = settings['gain']
                    exposure = settings['exposure']
                    settings_changed = False
                
                # Set AE control
                sensor.set_ae_control(ae_enable, auto_ag_en, auto_dg_en, min_ana_gain)
                
                # Only set manual values if not in auto mode
                if not ae_enable:
                    sensor.set_gain(gain)
                    sensor.set_exposure(exposure, 0)
                
            except Exception as e:
                print(f"\nSettings update error: {e}")
        
        time.sleep(0.1)

# Main
def main():
    global running, settings
    
    parser = argparse.ArgumentParser(description='Oculus Rift CV1 Camera with Auto Exposure')
    parser.add_argument('-g', '--gain', type=int, default=64, help='Initial gain (0-127)')
    parser.add_argument('-e', '--exposure', type=int, default=400, help='Initial exposure (1-3500)')
    parser.add_argument('-b', '--brightness', type=float, default=1.0, help='Brightness multiplier')
    parser.add_argument('-u', '--undistort', action='store_true', help='Enable undistortion')
    parser.add_argument('-a', '--auto-exposure', action='store_true', help='Enable auto exposure')
    parser.add_argument('--auto-ag', action='store_true', help='Enable auto analog gain')
    parser.add_argument('--auto-dg', action='store_true', help='Enable auto digital gain')
    args = parser.parse_args()
    
    settings['gain'] = max(0, min(127, args.gain))
    settings['exposure'] = max(1, min(3500, args.exposure))
    settings['brightness'] = max(0.1, min(3.0, args.brightness))
    settings['undistort'] = args.undistort
    settings['ae_enable'] = args.auto_exposure
    settings['auto_ag_en'] = args.auto_ag
    settings['auto_dg_en'] = args.auto_dg
    
    print("=" * 70)
    print("Oculus Rift CV1 Camera Viewer - Auto Exposure Control")
    print("=" * 70)
    print(f"Settings: Gain={settings['gain']}, Exposure={settings['exposure']}, "
          f"Brightness={settings['brightness']}")
    print(f"Auto Exposure: {settings['ae_enable']}, Auto AG: {settings['auto_ag_en']}, "
          f"Auto DG: {settings['auto_dg_en']}")
    print("=" * 70)
    
    ctx = usb1.USBContext()
    handle = ctx.openByVendorIDAndProductID(VID, PID)
    
    if not handle:
        print("\nERROR: Camera not found")
        return 1
    
    print("\n✓ Camera found")
    transfers = []
    
    try:
        handle.claimInterface(0)
        print("✓ Control interface claimed")
        
        controller = ESP770U(handle)
        controller.init()
        print("✓ Controller initialized")
        
        read_calibration(controller)
        
        sensor = AR0134(controller)
        sensor.init()
        print("✓ Sensor initialized")
        
        sensor.set_frame_timings(True)
        
        # Set initial AE control
        sensor.set_ae_control(
            settings['ae_enable'],
            settings['auto_ag_en'],
            settings['auto_dg_en'],
            settings['min_ana_gain']
        )
        
        if not settings['ae_enable']:
            sensor.set_gain(settings['gain'])
            sensor.set_exposure(settings['exposure'], 0)
        
        sensor.set_sync(False)
        
        ae_reg = sensor.get_ae_control()
        print(f"✓ Sensor configured (AE Control: 0x{ae_reg:04X})")
        
        handle.claimInterface(DATA_INTERFACE)
        print("✓ Data interface claimed")
        
        probe = bytearray([0x00, 0x00, 0x01, 0x04, 0x00, 0xEE, 0x02, 0x00,
                          0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                          0x00, 0x00, 0x12, 0x00, 0x00, 0x0C, 0x00, 0x00])
        
        try:
            handle.controlWrite(0x21, 0x01, 0x0100, 1, probe, timeout=1000)
            result = handle.controlRead(0xA1, 0x81, 0x0100, 1, 26, timeout=1000)
            handle.controlWrite(0x21, 0x01, 0x0200, 1, result, timeout=1000)
        except:
            pass
        
        handle.setInterfaceAltSetting(DATA_INTERFACE, ALT_SETTING)
        print("✓ Alt setting active")
        
        display_thread = threading.Thread(target=display_loop, daemon=True)
        display_thread.start()
        
        update_thread = threading.Thread(target=settings_update_thread, args=(sensor,), daemon=True)
        update_thread.start()
        print("✓ Threads started")
        
        handler = TransferHandler()
        
        for i in range(NUM_TRANSFERS):
            transfer = handle.getTransfer(iso_packets=PACKETS_PER_TRANSFER)
            buffer = bytearray(PACKET_SIZE * PACKETS_PER_TRANSFER)
            transfer.setIsochronous(ISO_ENDPOINT, buffer, callback=handler.callback, timeout=TIMEOUT_MS)
            transfer.submit()
            transfers.append(transfer)
        
        print(f"✓ {NUM_TRANSFERS} transfers active\n")
        
        time.sleep(1.0)
        
        if not settings['ae_enable']:
            sensor.set_exposure(settings['exposure'], 0)
            sensor.set_gain(settings['gain'])
        
        print("✓ Streaming\n")
        
        while running:
            try:
                ctx.handleEventsTimeout(tv=0.1)
            except (usb1.USBErrorInterrupted, KeyboardInterrupt):
                running = False
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    finally:
        running = False
        print("\n\nCleaning up...")
        
        for t in transfers:
            try:
                t.cancel()
            except:
                pass
        
        time.sleep(0.3)
        
        try:
            handle.setInterfaceAltSetting(DATA_INTERFACE, 0)
            handle.releaseInterface(DATA_INTERFACE)
            handle.releaseInterface(0)
            handle.close()
        except:
            pass
        
        print(f"Frames: {stats['frames']}")
        print("Done.")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())