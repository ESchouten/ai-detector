# Measuring inference without trading away detection quality

Speed comparisons are only meaningful when detection settings stay fixed. Raising `detection.interval`, lowering `imgsz`, choosing a smaller model or changing `frames_min` all change which events are found. Live capture decodes continuously but converts a frame to a picture only when a detector keeps it, and each inference batch scores only the newest retained frame of each camera; older frames are event context. A detector keeps `frame_retention` frames per `interval`, so with `interval: 0` it keeps every frame, and lowering `frame_retention` reduces conversion work when the event video does not need every frame. With an interval, a detector's cameras are sampled at shared moments and gathered into one batch, so an interval gives about one batch of all its cameras per interval; without that, cameras sampled at their own moments reached inference one or two at a time, and each small batch cost nearly as much as a full one.

The automatic TensorRT route has functional checks but has not been benchmarked or qualified for detection quality. Background engine building shares the GPU with monitoring and affects timings, so measure both during and after it.

## Timings in the running application

At the default `INFO` level each detector logs a summary every thirty seconds: frames, batches, average time per frame, the slowest batch and the memory in use, which is also logged as each model opens. `--log-level DEBUG` adds a line per prediction with total wall time, Ultralytics' preprocessing, inference and postprocessing per image, result mapping (which includes moving boxes to CPU memory) and the input shapes. Wall time includes SDK overhead and need not equal the sum of the stages.

Every thirty seconds each camera logs decoded frames per second, average read time and average resize and publication time. Read time includes waiting for the camera or network; it is not CPU decoding time. None of these lines measures how old an image was inside the camera's buffer, or delay in the browser.

Detectors that share a camera and a frame width share one resize per decoded frame, with identical pixels.

To compare Windows ML with CUDA, use the same model, cameras, `detection.interval`, `imgsz` and open previews, and compare the detector process's steady-state CPU use and processed frames per second after preparation. The ONNX startup log lists the session's providers, the device that prepares image tensors and whether I/O binding is active. A CPU provider in that list does not prove the model runs on the CPU, and a GPU provider does not prove every operation runs on the GPU; use ONNX Runtime profiling for that.

## Unified-memory hosts (Jetson)

On an 8 GB Jetson, CPU and GPU share one memory pool:

- All TensorRT engines (YOLO checkpoints, tag finders, and ONNX image embedding models) share one activation scratch buffer (`TensorRTWorkspace`), build with `max_aux_streams = 0` and widescreen `opt` heights, cap engine batch size to `4` (chunking larger camera sets transparently), and capture per-shape CUDA graphs.
- Preparing TensorRT FP16 engines for the ONNX embedding models avoids loading ONNX Runtime's CUDA execution provider alongside PyTorch and TensorRT.
- CPU ONNX Runtime sessions disable the CPU memory arena and memory pattern reuse, and cap intra-op threads; the container sets `CUDA_MODULE_LOADING=LAZY`, `PYTORCH_CUDA_ALLOC_CONF`, `OMP_WAIT_POLICY=PASSIVE`, and Node's `--max-old-space-size=384`.
- Empty-floor background updates run on the register's background worker rather than the detection thread, live-view queues retain box coordinates and image dimensions rather than full BGR frames, and kept floor maps stay compressed as lossless WebP.
- Checkpoint conversion (`to_onnx`, `to_core_ml`) and Core ML class-name inspection run in isolated helper subprocesses so exporter allocations never linger in the monitoring process; on macOS, Core ML compiles only the shapes cameras actually send rather than a throwaway square package at startup.
- Ear-tag OCR batches similarly wide words per picture, and event MP4 encoding runs `libx264` with `-preset veryfast -threads 2` and zero-copy `memoryview` piping to keep peak FFmpeg RAM low while encoding faster.

## Before relying on TensorRT

1. Compare the same model and settings on representative footage: day, night, crowded, partly hidden, difficult positives and empty scenes.
2. Check recall per relevant class, look at boxes and confidences near the configured thresholds, and replay labeled events at the original sampling rate. Detection mAP alone does not show that mounting or calving alerts are still raised.
3. Require a real improvement in speed or CPU use on the target machine and an explicitly accepted quality result. A successful engine build is neither.

The automated tests show that engine preparation runs, with blank images. They say nothing about a farm model's accuracy or a GPU's speed.
