import { error, type RequestHandler } from '@sveltejs/kit';
import { withIds } from '$lib/configuration';
import { configuration } from '$lib/server/configuration';
import { cameraSoftwareMissing } from '$lib/server/cameras/connection';
import { detector } from '$lib/server/detector-service';
import { getFfmpegPathWithFallback } from '$lib/server/ffmpeg';
import { createLiveStream } from '$lib/server/live-view';
import { previews } from '$lib/server/preview-pool';

export const GET: RequestHandler = async ({ url, request }) => {
	const cameras = withIds((await configuration.read()).cameras);
	const asked = (what: string) => {
		const ids = new Set(url.searchParams.getAll(what));
		return cameras.filter(({ id }) => ids.has(id));
	};
	const pictures = asked('picture');
	const frames = asked('frames').map(({ id }) => id);
	if (!pictures.length && !frames.length) error(404, 'Camera not found.');
	const executable = await getFfmpegPathWithFallback();
	if (!executable) error(503, cameraSoftwareMissing().message);
	return new Response(
		createLiveStream(
			detector.live,
			pictures,
			frames,
			(source, signal) => previews.open(source, executable, signal),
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
