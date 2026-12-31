<script lang="ts" module>
	/** About how wide and high the pill with this label is, in pixels, before it is drawn. */
	export function pillSize(label: string, small: boolean): [number, number] {
		const names = label.replace('?', '').length;
		return small ? [32 + 7 * names, 20] : [48 + 9 * names, 28];
	}
</script>

<script lang="ts">
	import { Check } from '@lucide/svelte';
	import type { LiveIdentity } from '#lib/generated/contract.ts';
	import { identityNames } from '#lib/live-boxes.ts';
	// Who an individual is, wherever it is shown live: its name with a check mark, or with a question
	// mark the names it only resembles.
	let {
		identity,
		small,
		selected
	}: {
		identity: LiveIdentity;
		small: boolean;
		/** Whether it is the one being named; it stands out. */
		selected: boolean;
	} = $props();
	const sure = $derived(identity.name !== null);
</script>

<span
	class={[
		'flex flex-none overflow-hidden rounded-full leading-none font-semibold drop-shadow-md',
		small ? 'h-5 text-[0.6875rem]' : 'h-7 text-sm',
		selected && 'ring-2 ring-white'
	]}
>
	<span
		class={[
			'flex items-center bg-white whitespace-nowrap text-neutral-800',
			small ? 'px-1.5' : 'px-2.5'
		]}
	>
		{identityNames(identity).join(' / ')}
	</span>
	<span
		class={[
			'flex items-center justify-center',
			small ? 'w-5' : 'w-7',
			sure ? 'bg-blue-600 text-white' : 'bg-amber-400 text-neutral-900'
		]}
	>
		{#if sure}
			<Check class={small ? 'size-3' : 'size-4'} strokeWidth={3} />
		{:else}
			<span class="font-bold">?</span>
		{/if}
	</span>
</span>
