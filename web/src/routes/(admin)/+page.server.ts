import { redirect } from '@sveltejs/kit';
import { configuration } from '#lib/server/configuration/index.ts';

export async function load() {
	const { cameras, detectors } = await configuration.read();
	if (!Object.keys(cameras).length) redirect(302, '/setup');
	redirect(302, Object.keys(detectors).length ? '/detections' : '/streams');
}
