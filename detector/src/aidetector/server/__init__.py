"""The server of AI Detector: what people set and see, in an app or a browser.

`aidetector --serve` runs it as a process of its own, which starts the detector
with `--managed` and watches over it, and never loads a model itself: the app
stays reachable while the detector prepares, crashes or restarts. It keeps the
settings, the recordings and the names people give, connects the outside
systems and passes on what the cameras show. Its API speaks in codes and
numbers; the app puts them into words.
"""
