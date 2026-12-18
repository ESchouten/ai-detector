import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { json } from '@sveltejs/kit';
import { DATA_DIRECTORY } from '$lib/server/application-paths';
import type { RequestHandler } from './$types';

export const GET: RequestHandler = async () => {
	const file = path.join(DATA_DIRECTORY, 'fingerprints_status.json');
	try {
		const raw = await readFile(file, 'utf8');
		return json(JSON.parse(raw));
	} catch {
		return json({
			version: 1,
			updated_at: null,
			total_approved: 0,
			total_rejected: 0,
			by_label: {},
			recent_matches: []
		});
	}
};
