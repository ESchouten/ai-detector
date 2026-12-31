import { individuals } from '#lib/server/individuals.ts';
import { exportIdentities } from '#lib/server/identities-export.ts';
import type { RequestHandler } from './$types';

export const GET: RequestHandler = ({ request }) => exportIdentities(individuals, request);
