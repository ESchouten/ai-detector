import { error } from '@sveltejs/kit';
import * as v from 'valibot';
import type { RequestHandler } from './$types';
import { recordingExportInput } from '#lib/detections.ts';
import { individuals } from '#lib/server/individuals.ts';
import { recordings } from '#lib/server/recordings.ts';
import { exportRecordings } from '#lib/server/recording-export.ts';

export const GET: RequestHandler = async ({ url, request }) => {
	const parsed = v.safeParse(recordingExportInput, Object.fromEntries(url.searchParams));
	if (!parsed.success) error(400, parsed.issues[0].message);
	const nameOf = parsed.output.individual ? await individuals.nameLookup() : undefined;
	return exportRecordings(recordings, parsed.output, request, nameOf);
};
