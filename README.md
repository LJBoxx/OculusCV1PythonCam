# OculusCV1PythonCam
A python script to view the camera feed from the oculus cv1 sensor on windows.

## Features
- Live camera streaming via USB  
- Manual or automatic exposure and gain control  
- Optional image undistortion using built-in calibration data  
- Real-time display with brightness and exposure adjustments  

## Installation
```bash
pip install numpy opencv-python pyusb libusb1
````
And use zadig to change the driver to **libusbK**

## Usage

```bash
python ocu_cam.py [-g GAIN] [-e EXPOSURE] [-b BRIGHTNESS] [-u] [-a]
```

Example:

```bash
python ocu_cam.py -g 64 -e 400
```

## License
GPL-3.0 or later
