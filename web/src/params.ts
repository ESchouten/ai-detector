import { defineParams } from '@sveltejs/kit/params';
import { kindInput } from '#lib/individuals.ts';

export const params = defineParams({ kind: kindInput });
