# Tea Estate Drone Survey

Run a four-drone tea estate survey on an Apple Silicon Mac. Gazebo supplies
four simulated camera feeds. The browser shows the feeds beside a stitched,
north-up view of the discoloured patch.

![Example of the simulated tea estate and the patch detected in all four camera views](docs/sample-survey.png)

## Start on an M1 Mac

Use the Mac's built-in Terminal. macOS Sequoia 15 or newer is recommended
because the current Homebrew setup supports those releases. You may need the
Mac's administrator password on the first run. [Gazebo Jetty for macOS](https://gazebosim.org/docs/jetty/install_osx/) · [Homebrew](https://brew.sh/)

1. On this GitHub page, click the green **Code** button and choose **Download ZIP**. Unzip it in Finder. If you received the ZIP directly, start by unzipping it.
2. Open **Terminal** from Spotlight. Type `cd` followed by a space, drag the **unzipped folder** into the Terminal window, and press **Return**.
3. Paste this command into Terminal and press **Return**.

   ```bash
   bash start-mac.sh
   ```

If Apple asks to install **Command Line Tools**, approve the installation.
When it finishes, run the same command again. The script installs missing
dependencies, builds the camera receiver, and opens the viewer in your
browser. The first Gazebo download can take a while. Keep Terminal open
while it runs.

## What to look for

The viewer should say **4/4 feeds live**. In the stitched view, a gold outline
marks the patch seen by all four cameras. The sample estate should show
about **0.37 hectares** of discolouration.

After roughly 12 seconds of simulator time, **Download MP4** and
**Download AI input ZIP** become available. The ZIP contains the clip, a clean
stitched image, a patch mask, and a `twin.json` file with the boundary,
local coordinates, and frame timestamps.

Press **Control+C** in Terminal to stop the demo. To start again, go to the
same folder and run `bash start-mac.sh`. The viewer runs locally on your Mac;
ArduPilot, QGroundControl, a Linux VM, and a sign-in to an AI service are
unnecessary for this demo.

## If something doesn't work

- **The browser didn't open.** While the script is running, open the [local viewer](http://127.0.0.1:8765/).
- **Port 8765 is in use.** Stop your previous run or use `TEA_PORT=8766 bash start-mac.sh`. The script prints the viewer address.
- **Gazebo or the camera receiver stopped.** Open `.run/gazebo.log` and `.run/viewer.log` in the project folder, or run `tail -n 25 .run/gazebo.log .run/viewer.log` in Terminal.
- **Terminal reports an Intel Mac.** Open Terminal natively on the M1, with **Open using Rosetta** unchecked if that option is enabled.

## How it works

Four fixed survey rigs stream Gazebo RGB images at one frame per simulated
second. The program matches timestamps and uses the known camera positions and
flat terrain to stitch a 0.5 m-per-pixel view. The patch boundary is where
all four image detections agree. This is a simulation of image capture and
reconstruction with local metre coordinates. Moving flight paths, real-world
GPS and a diagnosis of the cause would require additional data.

The viewer serves the five MJPEG streams under `/stream/`. A model or local
program can start with `/api/twin.json` and use the referenced image and mask
under `/api/`. The downloadable AI ZIP is paired with the last frame used in
the recorded clip.
