import { error } from '@sveltejs/kit';
import { configuration } from '#lib/server/configuration/index.ts';
import { knownKinds } from '#lib/server/kinds.ts';
import { UserError } from '#lib/user-error.ts';
import type { LayoutServerLoad } from './$types';

/**
 * Every page here needs readable settings. Finding out here shows the reason and the way to
 * recover on one page, instead of each page failing in its own way while it renders.
 */
export const load: LayoutServerLoad = async () => {
	try {
		await configuration.read();
	} catch (cause) {
		if (cause instanceof UserError) error(500, cause.message);
		throw cause;
	}
	return { kinds: knownKinds() };
};
