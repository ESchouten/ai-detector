import { error, type RequestHandler } from '@sveltejs/kit';
import { withIds } from '#lib/configuration.ts';
import { configuration } from '#lib/server/configuration/index.ts';
import { cameraSoftware } from '#lib/server/cameras/index.ts';
import { detector } from '#lib/server/detector-service.ts';
import { createLiveStream } from '#lib/server/live-view.ts';
import { previews } from '#lib/server/preview-pool.ts';

export const GET: RequestHandler = async ({ url, request }) => {
	const cameras = withIds((await configuration.read()).cameras);
	const asked = (what: string) => {
		const ids = new Set(url.searchParams.getAll(what));
		return cameras.filter(({ id }) => ids.has(id));
	};
	const pictures = asked('picture');
	const frames = asked('frames').map(({ id }) => id);
	if (!pictures.length && !frames.length) error(404, 'Camera not found.');
	const executable = await cameraSoftware().catch(({ message }) => error(503, message));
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
