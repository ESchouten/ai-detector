import { error } from '@sveltejs/kit';
import * as v from 'valibot';
import type { RequestHandler } from './$types';
import { recordingExportInput } from '$lib/detections';
import { individuals } from '$lib/server/individuals';
import { recordings } from '$lib/server/recordings';
import { exportRecordings } from '$lib/server/recording-export';

export const GET: RequestHandler = async ({ url, request }) => {
	const parsed = v.safeParse(recordingExportInput, Object.fromEntries(url.searchParams));
	if (!parsed.success) error(400, parsed.issues[0].message);
	const nameOf = parsed.output.individual ? await individuals.nameLookup() : undefined;
	return exportRecordings(recordings, parsed.output, request, nameOf);
};
