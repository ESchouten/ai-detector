import { error, type RequestHandler } from '@sveltejs/kit';
import path from 'node:path';
import { withIds } from '$lib/configuration';
import { DATA_DIRECTORY } from '$lib/server/application-paths';
import { configuration } from '$lib/server/configuration';
import { createPictureStream } from '$lib/server/camera-pictures';
import { cameraSoftwareMissing } from '$lib/server/cameras/connection';
import { getFfmpegPathWithFallback } from '$lib/server/ffmpeg';
import { createLivePictureStream } from '$lib/server/live-preview';
import { previews } from '$lib/server/preview-pool';

export const GET: RequestHandler = async ({ url, request }) => {
	const saved = withIds((await configuration.read()).cameras);
	const ids = new Set(url.searchParams.getAll('camera'));
	const cameras = saved.filter((camera) => ids.has(camera.id));
	if (!cameras.length) error(404, 'Camera not found.');
	const executable = await getFfmpegPathWithFallback();
	if (!executable) error(503, cameraSoftwareMissing().message);
	return new Response(
		createPictureStream(
			cameras,
			({ id, source }, signal) =>
				createLivePictureStream(
					path.join(DATA_DIRECTORY, 'live'),
					id,
					(stopped) => previews.open(source, executable, stopped),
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
