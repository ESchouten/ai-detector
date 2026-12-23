import { error, type RequestHandler } from '@sveltejs/kit';
import path from 'node:path';
import { DATA_DIRECTORY } from '$lib/server/application-paths';
import { configuration } from '$lib/server/configuration';
import { createCameraOverlayStream, previewTargets } from '$lib/server/live-preview';

export const GET: RequestHandler = async ({ url, request }) => {
	const config = await configuration.read();
	const cameras = [...new Set(url.searchParams.getAll('camera'))].filter(
		(id) => id in config.cameras
	);
	if (!cameras.length) error(404, 'Camera not found.');
	return new Response(
		createCameraOverlayStream(
			path.join(DATA_DIRECTORY, 'live'),
			previewTargets(config, cameras),
			request.signal
		),
		{
			headers: {
				'Content-Type': 'text/event-stream',
				'Cache-Control': 'no-store',
				'X-Accel-Buffering': 'no'
			}
		}
	);
};
