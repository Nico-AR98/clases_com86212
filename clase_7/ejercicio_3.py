import pyttsx3

engine = pyttsx3.init()

engine.setProperty("rate", 120)
engine.say("This system generates speech without an internet connection.")
engine.runAndWait()

