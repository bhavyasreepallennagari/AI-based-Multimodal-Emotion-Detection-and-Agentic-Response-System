import customtkinter as ctk
import threading
import time
from collections import Counter

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from video_emotion import run_video_stream
from audio_emotion import record_and_predict_audio
from fusion import fuse_emotions
from text_emotion import predict_text_emotion
from agent import run_agent

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Emotion AI Dashboard")
        self.geometry("1100x700")

        self.current_emotion = None
        self.emotion_history = []

        # Tabs
        self.tabs = ctk.CTkTabview(self)
        self.tabs.pack(fill="both", expand=True, padx=20, pady=20)

        self.tabs.add("🎥 Multimodal")
        self.tabs.add("🤖 Recommendation")

        self.build_multimodal()
        self.build_recommendation()

    # ================= MULTIMODAL =================
    def build_multimodal(self):
        tab = self.tabs.tab("🎥 Multimodal")

        # Camera feed
        self.video_label = ctk.CTkLabel(tab, text="")
        self.video_label.pack(pady=10)

        # Mic indicator
        self.mic_label = ctk.CTkLabel(tab, text="🎤 Idle", text_color="gray")
        self.mic_label.pack(pady=5)

        # Buttons
        btn_frame = ctk.CTkFrame(tab)
        btn_frame.pack(pady=10)

        self.start_btn = ctk.CTkButton(btn_frame, text="▶ Start", command=self.start_multi)
        self.start_btn.grid(row=0, column=0, padx=10)

        self.stop_btn = ctk.CTkButton(btn_frame, text="⛔ Stop", command=self.stop_multi)
        self.stop_btn.grid(row=0, column=1, padx=10)

        # Chart area
        self.chart_frame = ctk.CTkFrame(tab)
        self.chart_frame.pack(fill="both", expand=True, padx=20, pady=10)

        self.stop_flag = [False]

    def start_multi(self):
        self.stop_flag[0] = False
        self.emotions = []
        self.emotion_history.clear()

        # Video thread
        self.video_thread = threading.Thread(
            target=run_video_stream,
            args=(self.video_label, self.stop_flag, self.emotions)
        )
        self.video_thread.start()

        # Audio thread
        self.audio_thread = threading.Thread(target=self.run_audio_multi)
        self.audio_thread.start()

        # Chart update thread
        self.chart_thread = threading.Thread(target=self.update_chart_live)
        self.chart_thread.start()

    def run_audio_multi(self):
        self.mic_label.configure(text="🎤 Recording...", text_color="green")

        self.audio_emotion = record_and_predict_audio(10)

        self.mic_label.configure(text="🎤 Done", text_color="gray")

    def update_chart_live(self):
        while not self.stop_flag[0]:
            if self.emotions:
                latest = self.emotions[-1]
                self.emotion_history.append(latest)
                self.plot_chart()

            time.sleep(1)

    def plot_chart(self):
        for widget in self.chart_frame.winfo_children():
            widget.destroy()

        counts = Counter(self.emotion_history)

        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.bar(counts.keys(), counts.values())
        ax.set_title("Emotion Trend")

        canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def stop_multi(self):
        self.stop_flag[0] = True
        self.video_thread.join()

        if self.emotions:
            video_emotion = max(set(self.emotions), key=self.emotions.count)
        else:
            video_emotion = "No Face"

        final = fuse_emotions(video_emotion, self.audio_emotion)

        self.current_emotion = final

        self.run_agent_pipeline()

    # ================= RECOMMENDATION =================
    def build_recommendation(self):
        tab = self.tabs.tab("🤖 Recommendation")

        self.rec_title = ctk.CTkLabel(
            tab, text="Agent Recommendation",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        self.rec_title.pack(pady=10)

        self.rec_type = ctk.CTkLabel(tab, text="")
        self.rec_type.pack(pady=5)

        self.rec_reason = ctk.CTkLabel(tab, text="")
        self.rec_reason.pack(pady=5)

        self.rec_message = ctk.CTkTextbox(tab, height=200)
        self.rec_message.pack(padx=20, pady=10, fill="both")

    # ================= AGENT =================
    def run_agent_pipeline(self):
        def task():
            plan, message = run_agent(self.current_emotion)

            self.rec_type.configure(text=f"Type: {plan.get('intervention_type')}")
            self.rec_reason.configure(text=f"Reason: {plan.get('reason')}")

            self.rec_message.delete("1.0", "end")
            self.rec_message.insert("end", message)

            self.tabs.set("🤖 Recommendation")

        threading.Thread(target=task, daemon=True).start()


if __name__ == "__main__":
    app = App()
    app.mainloop()