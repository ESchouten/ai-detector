import { redirect } from '@sveltejs/kit';
import { resolve } from '$app/paths';
import { configuration } from '#lib/server/configuration/index.ts';
import { setupStep } from '#lib/setup.ts';
import type { PageServerLoad } from './$types';

export const load: PageServerLoad = async ({ url }) => {
	const { cameras, detectors } = await configuration.read();
	const requested = url.searchParams.get('step');
	const step = setupStep(requested, Object.keys(cameras).length, Object.keys(detectors).length);
	// Keep the step in the address: saving the first camera or detector must not change the page
	// under someone who is still adding more.
	if (requested !== step) redirect(302, resolve(`setup?step=${step}`));
	return { step };
};
