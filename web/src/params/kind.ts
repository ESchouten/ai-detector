import * as v from 'valibot';
import type { ParamMatcher } from '@sveltejs/kit';
import { kindInput } from '$lib/individuals';

export const match: ParamMatcher = (param) => v.is(kindInput, param);
