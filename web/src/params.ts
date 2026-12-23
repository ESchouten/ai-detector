import { defineParams } from '@sveltejs/kit/params';
import * as v from 'valibot';
import { kindInput } from '#lib/individuals.ts';

const matchKind = (param: string) => v.is(kindInput, param);

export const params = defineParams({
	kind: (param) => (matchKind(param) ? param : undefined)
});
