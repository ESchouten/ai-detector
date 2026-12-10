import { command, query } from '$app/server';
import * as v from 'valibot';
import { recordings as archive } from '$lib/server/recordings';
import { configuration } from '$lib/server/configuration';
import { individuals } from '$lib/server/individuals';
import {
	detectionFilterInput,
	recordingPresets,
	recordingExportInput,
	reviewDetectionInput
} from '$lib/detections';

export const reviewDetection = command(reviewDetectionInput, ({ validated, ...address }) =>
	archive.review(address, validated, 'web')
);

export const removeDetection = command(v.omit(reviewDetectionInput, ['validated']), (address) =>
	archive.remove(address)
);

export const getDetectionReviews = query(
	v.pipe(v.array(v.omit(reviewDetectionInput, ['validated'])), v.maxLength(100)),
	(addresses) =>
		Promise.all(
			addresses.map(async (address) => ({ ...address, review: await archive.readReview(address) }))
		)
);

export const getTypes = query(() => archive.types());
export const getRecordingPresets = query(async () => recordingPresets(await configuration.read()));
async function individualNameLookup(individual?: string) {
	if (!individual) return undefined;
	const names = await individuals.sightingNames();
	return (sighting: string) => (Object.hasOwn(names, sighting) ? names[sighting] : undefined);
}

export const getExportCount = query(
	recordingExportInput,
	async (filter) =>
		(await archive.locations(filter, await individualNameLookup(filter.individual))).length
);

export const getDetectionPage = query(detectionFilterInput, async (filter) =>
	archive.page(filter, await individualNameLookup(filter.individual))
);
