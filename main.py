import argparse

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.widgets import Slider

import data
import volume
from model import Segmenter

VIEW_NAMES = {"2CH": "two-chamber view", "4CH": "four-chamber view"}
VIEW_COLORS = {"2CH": "#0072B2", "4CH": "#D55E00"}
NETWORK_COLOR = "#E69F00"
DISC_COLOR = "#CC79A7"


def outline(mask):
    """
    Longest outer contour of a mask, closed so it can be plotted as a line.
    :param mask: boolean mask
    :return: points (x, y)
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2))
    points = max(contours, key=len)[:, 0, :]
    return np.vstack([points, points[:1]])


def load_view(segmenter, patient, view):
    """
    Everything the demo needs for one view.
    :param segmenter: Segmenter used on the frames
    :param patient: patient number
    :param view: "2CH" or "4CH"
    :return: dict with frames, masks, volume curve, discs, expert masks and frame times
    """
    frames, spacing = data.sequence(patient, view)
    info = data.info(patient, view)
    masks = segmenter(frames)
    volumes, found = volume.curve(masks, spacing)
    doctor = {info["ed"]: data.frame(patient, view, "ED")[1] == data.LV,
              info["es"]: data.frame(patient, view, "ES")[1] == data.LV}
    return {"frames": frames, "masks": masks, "info": info, "volumes": volumes, "discs": found,
            "doctor": doctor, "time": np.arange(len(frames)) / info["fps"]}


class Demo:
    def __init__(self, patient):
        """
        Load both views of a patient, build the window and connect the timer and the keys.
        :param patient: patient number
        """
        segmenter = Segmenter()
        self.patient = patient
        self.views = {view: load_view(segmenter, patient, view) for view in data.VIEWS}
        self.duration = max(track["time"][-1] for track in self.views.values())
        self.step = min(1 / track["info"]["fps"] for track in self.views.values())
        self.playing = False
        self.figure = plt.figure(f"CAMUS patient {patient}", figsize=(14, 8))
        self.draw_layout()
        self.update_cycle(8.0)
        self.timer = self.figure.canvas.new_timer(interval=80)
        self.timer.add_callback(self.tick)
        self.figure.canvas.mpl_connect("key_press_event", self.key)

    def draw_layout(self):
        self.images, self.network, self.doctor, self.disc_lines, self.titles = {}, {}, {}, {}, {}
        for k, (view, track) in enumerate(self.views.items()):
            axis = self.figure.add_axes([0.02 + 0.33 * k, 0.42, 0.31, 0.53])
            axis.set_axis_off()
            self.images[view] = axis.imshow(track["frames"][0], cmap="gray", vmin=0, vmax=255)
            self.network[view], = axis.plot([], [], color=NETWORK_COLOR, linewidth=1.5)
            self.doctor[view], = axis.plot([], [], color="white", linewidth=1.2, linestyle="--")
            self.disc_lines[view] = LineCollection([], colors=DISC_COLOR, linewidths=0.8)
            axis.add_collection(self.disc_lines[view])
            self.titles[view] = axis.set_title("")
        self.text = self.figure.text(0.68, 0.93, "", family="monospace", fontsize=10.5, va="top")
        self.curve_axis = self.figure.add_axes([0.07, 0.17, 0.9, 0.2])
        self.curve_axis.set_xlabel("time (s)     circle = end-diastole (largest volume), "
                                   "square = end-systole (smallest volume)")
        self.curve_axis.set_ylabel("volume (ml)")
        self.curve_axis.grid(alpha=0.3)
        self.smooth_lines, self.markers = {}, {}
        for view, track in self.views.items():
            color = VIEW_COLORS[view]
            self.curve_axis.plot(track["time"], track["volumes"], color=color, alpha=0.3, linewidth=1)
            self.smooth_lines[view], = self.curve_axis.plot([], [], color=color, linewidth=2, label=VIEW_NAMES[view])
            self.markers[view] = [self.curve_axis.plot([], [], shape, color=color, markerfacecolor="none",
                                                       markersize=9)[0] for shape in ("o", "s")]
        self.cursor = self.curve_axis.axvline(0, color="gray", linewidth=1)
        self.curve_axis.legend(loc="upper right")
        self.time_slider = Slider(self.figure.add_axes([0.14, 0.075, 0.58, 0.03]), "time (s)", 0, self.duration,
                                  valinit=0)
        self.cutoff_slider = Slider(self.figure.add_axes([0.14, 0.03, 0.58, 0.03]), "Fourier cutoff (Hz)", 1, 20,
                                    valinit=8, valstep=0.5)
        self.time_slider.on_changed(self.show_time)
        self.cutoff_slider.on_changed(self.update_cycle)

    def update_cycle(self, cutoff):
        """
        Smooth the curves again, pick ED and ES and redo the volumes and the text.
        :param cutoff: Fourier cutoff in Hz, from the slider
        """
        chosen = []
        for view, track in self.views.items():
            smooth = volume.smooth(track["volumes"], track["info"]["fps"], cutoff)
            track["ed"], track["es"] = volume.phases(smooth)
            self.smooth_lines[view].set_data(track["time"], smooth)
            for marker, index in zip(self.markers[view], (track["ed"], track["es"])):
                marker.set_data([track["time"][index]], [smooth[index]])
            chosen.append((track["discs"][track["ed"]], track["discs"][track["es"]]))
        edv, esv, ef = volume.biplane((chosen[0][0], chosen[1][0]), (chosen[0][1], chosen[1][1]))
        self.curve_axis.relim()
        self.curve_axis.autoscale_view()
        lines = [f"patient {self.patient}, {data.group_of(self.patient)} set", "", f"{'':19}my result  doctor"]
        for view, track in self.views.items():
            info = track["info"]
            lines.append(VIEW_NAMES[view])
            for phase, name in (("ed", "end-diastole"), ("es", "end-systole")):
                lines.append(f"  {name:<17}frame {track[phase] + 1:<5}frame {info[phase] + 1}")
        lines += ["", f"{'end-diastolic volume':<21}{edv:5.0f} ml   full heart",
                  f"{'end-systolic volume':<21}{esv:5.0f} ml   empty heart",
                  f"{'ejection fraction':<21}{ef:5.1f} %    my result",
                  f"{'ejection fraction':<21}{self.views['4CH']['info']['ef']:5.0f} %    doctor", "",
                  "orange line   network contour", "white dashes  doctor contour", "pink lines    Simpson discs"]
        self.text.set_text("\n".join(lines))
        self.show_time(self.time_slider.val)

    def show_time(self, time):
        """
        Show the frame at this time in both views, with contours and discs.
        :param time: seconds from the start, from the slider
        """
        for view, track in self.views.items():
            index = min(int(round(time * track["info"]["fps"])), len(track["frames"]) - 1)
            self.images[view].set_data(track["frames"][index])
            self.network[view].set_data(*outline(track["masks"][index]).T)
            doctor = outline(track["doctor"][index]) if index in track["doctor"] else np.zeros((0, 2))
            self.doctor[view].set_data(*doctor.T)
            disc = track["discs"][index]
            self.disc_lines[view].set_segments(list(disc["ends"]) + [disc["axis"]] if disc else [])
            phase = ", end-diastole" if index == track["ed"] else ", end-systole" if index == track["es"] else ""
            self.titles[view].set_text(f"{VIEW_NAMES[view]}, frame {index + 1}/{len(track['frames'])}{phase}")
        self.cursor.set_xdata([time, time])
        self.figure.canvas.draw_idle()

    def tick(self):
        time = self.time_slider.val + self.step
        self.time_slider.set_val(0.0 if time > self.duration + 1e-9 else time)

    def key(self, event):
        """
        Space plays or pauses, left and right move one frame.
        :param event: key press from matplotlib
        """
        if event.key == " ":
            self.playing = not self.playing
            if self.playing:
                self.timer.start()
            else:
                self.timer.stop()
        elif event.key in ("left", "right"):
            change = self.step if event.key == "right" else -self.step
            self.time_slider.set_val(float(np.clip(self.time_slider.val + change, 0, self.duration)))

    def show(self):
        window = self.figure.canvas.manager.window
        plt.show(block=False)
        window.update()
        window.state("zoomed")
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("patient", type=int)
    Demo(parser.parse_args().patient).show()


if __name__ == "__main__":
    main()
