import { fail } from '@sveltejs/kit';
import * as v from 'valibot';
import { nameSightingsInput, sightingIdInput } from '$lib/individuals';
import { configuration } from '$lib/server/configuration';
import { individuals } from '$lib/server/individuals';
import { SightingMissingError } from '$lib/server/individuals-folder';
import type { Actions, PageServerLoad } from './$types';

export const load: PageServerLoad = async () => {
	const { app, config } = await configuration.read();
	// Identities are recognised per outlined track, so only cameras a tracking detector with a
	// segmentation model watches show them.
	const cameras = app.streams
		.filter((camera) =>
			config.detectors.some(
				(rule) =>
					rule.yolo?.tracking &&
					rule.yolo.task === 'segment' &&
					rule.detection.source.includes(camera.source)
			)
		)
		.map((camera) => ({ id: camera.id, label: camera.label ?? 'Camera' }));
	return { overview: await individuals.overview(), cameras };
};

/** The sightings a form lists, or null when they are not sighting IDs. */
async function listed(request: Request): Promise<string[] | null> {
	const form = await request.formData();
	const parsed = v.safeParse(v.array(sightingIdInput), form.getAll('sighting'));
	return parsed.success ? parsed.output : null;
}

export const actions: Actions = {
	name: async ({ request }) => {
		const form = await request.formData();
		// The Yes button sends the name it asked about; the name field sends a typed one.
		const guess = form.get('confirm');
		const parsed = v.safeParse(nameSightingsInput, {
			sightings: form.getAll('sighting'),
			name: guess ?? form.get('name') ?? '',
			confirmed: guess !== null
		});
		if (!parsed.success) return fail(400, { message: parsed.issues[0].message });
		try {
			await individuals.name(parsed.output.sightings, parsed.output.name, parsed.output.confirmed);
		} catch (error) {
			if (error instanceof SightingMissingError) return fail(400, { message: error.message });
			throw error;
		}
		return { named: parsed.output.name };
	},
	unname: async ({ request }) => {
		const sightings = await listed(request);
		if (!sightings) return fail(400, { message: 'Reload the page and try again.' });
		await individuals.unname(sightings);
	},
	discard: async ({ request }) => {
		const sightings = await listed(request);
		if (!sightings) return fail(400, { message: 'Reload the page and try again.' });
		await individuals.discard(sightings);
	}
};
