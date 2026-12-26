/** The list with this one in it, or without it. */
export const toggled = (list: string[], id: string, on: boolean): string[] =>
	on ? [...list, id] : list.filter((other) => other !== id);
