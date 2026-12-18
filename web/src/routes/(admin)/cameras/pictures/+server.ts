import { error, type RequestHandler } from '@sveltejs/kit';
import path from 'node:path';
import { DATA_DIRECTORY } from '$lib/server/application-paths';
import { configuration } from '$lib/server/configuration';
import { createPictureStream } from '$lib/server/camera-pictures';
import { cameraSoftwareMissing } from '$lib/server/cameras/connection';
import { getFfmpegPathWithFallback } from '$lib/server/ffmpeg';
import { createSharedPictureStream } from '$lib/server/live-preview';
import { previews } from '$lib/server/preview-pool';
import { sourceKey } from '$lib/server/source-key';

export const GET: RequestHandler = async ({ url, request }) => {
	const { app } = await configuration.read();
	const ids = new Set(url.searchParams.getAll('camera'));
	const cameras = app.streams
		.filter((camera) => ids.has(camera.id))
		.map((camera) => ({ id: camera.id, source: camera.source }));
	if (!cameras.length) error(404, 'Camera not found.');
	const executable = await getFfmpegPathWithFallback();
	const liveDirectory = path.join(DATA_DIRECTORY, 'live');
	return new Response(
		createPictureStream(
			cameras,
			(source, signal) =>
				createSharedPictureStream(
					liveDirectory,
					sourceKey(source, DATA_DIRECTORY),
					(fallbackSignal) => {
						if (!executable) {
							return new ReadableStream({
								start(controller) {
									controller.error(new Error(cameraSoftwareMissing().message));
								}
							});
						}
						return previews.open(source, executable, fallbackSignal);
					},
					signal
				),
			request.signal
		),
		{
			headers: {
				'Content-Type': 'application/octet-stream',
				'Cache-Control': 'no-store',
				'X-Accel-Buffering': 'no'
			}
		}
	);
};
