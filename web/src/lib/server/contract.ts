import Ajv from 'ajv/dist/2020.js';
import schema from '../../../../config/contract.schema.json' with { type: 'json' };
import type { Contract } from '../generated/contract.ts';
import { readJson } from './json-file.ts';

/** What the detector or an earlier version wrote is not as the contract says. */
export class ContractError extends Error {}

// A file of an earlier version gets what it lacks and loses what is no longer used.
const ajv = new Ajv({
	useDefaults: true,
	removeAdditional: true,
	// Defaults are only filled in where a definition stands by itself.
	inlineRefs: false,
	formats: { 'date-time': (value: string) => !Number.isNaN(Date.parse(value)) }
}).addSchema(schema, 'contract');

/** Checks one of the files or messages that the detector and this application share, in place. */
export function checked<Kind extends keyof Contract>(kind: Kind, value: unknown): Contract[Kind] {
	const validate = ajv.getSchema(`contract#/properties/${kind}`)!;
	if (validate(value)) return value as Contract[Kind];
	throw new ContractError(/* @wc-ignore */ `Invalid ${kind}: ${ajv.errorsText(validate.errors)}`);
}

/** Reads such a file; null while there is none. */
export async function readShared<Kind extends keyof Contract>(
	kind: Kind,
	file: string
): Promise<Contract[Kind] | null> {
	const value = await readJson(file);
	return value === null ? null : checked(kind, value);
}
