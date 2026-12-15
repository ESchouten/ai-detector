import { individuals } from '$lib/server/individuals';
import { exportIdentities } from '$lib/server/identities-export';
import type { RequestHandler } from './$types';

export const GET: RequestHandler = ({ request }) => exportIdentities(individuals, request);
