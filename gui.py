"""SpamShield desktop window (Tkinter). Run `python gui.py`."""
import tkinter as tk

from spamshield.predict import classify

BG, PANEL, TEXT, MUTED = "#0f1720", "#1a2530", "#e8eef4", "#93a4b5"
RED, GREEN = "#ff6b5e", "#3ecf8e"


def main():
    root = tk.Tk()
    root.title("SpamShield")
    root.configure(bg=BG, padx=24, pady=24)

    tk.Label(root, text="Paste a message", bg=BG, fg=TEXT, font=("", 14, "bold")).pack(anchor="w")
    box = tk.Text(root, width=60, height=8, bg=PANEL, fg=TEXT, insertbackground=TEXT,
                  relief="flat", padx=12, pady=12, wrap="word")
    box.pack(pady=12)
    verdict = tk.Label(root, bg=BG, fg=MUTED, font=("", 14, "bold"), text="No message checked yet")
    detail = tk.Label(root, bg=BG, fg=MUTED, wraplength=480, justify="left")

    def check():
        message = box.get("1.0", "end").strip()
        if not message:
            verdict.config(text="Type a message first", fg=MUTED)
            detail.config(text="")
            return
        result = classify(message)
        spam = result["label"] == "spam"
        verdict.config(text="Spam" if spam else "Looks safe", fg=RED if spam else GREEN)
        text = f"Spam probability: {result['spam_probability']:.1%}"
        if result["signals"]:
            text += "\nSignals: " + ", ".join(result["signals"])
        detail.config(text=text)

    tk.Button(root, text="Check message", command=check).pack(anchor="w")
    verdict.pack(anchor="w", pady=(16, 4))
    detail.pack(anchor="w")
    root.mainloop()


if __name__ == "__main__":
    main()
