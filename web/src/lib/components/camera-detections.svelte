<script lang="ts" module>
	import { resolve } from '$app/paths';
	import type { LiveBox, LiveFrame } from '#lib/generated/contract.ts';
	import { LiveStream } from '#lib/live-stream.ts';
	/** What the cameras show now and what is found there, for every component that shows it. */
	export const live = new LiveStream(async (query, signal) => {
		const response = await fetch(`${resolve('cameras/live')}?${query}`, { signal });

		if (!response.ok || !response.body)
			throw new Error(/* @wc-ignore */ 'The live view is unavailable.');

		return response.body;
	});
</script>

<script lang="ts">
	import { detectionBoxLabel } from '#lib/live-boxes.ts';
	import DetectionBoxes from './detection-boxes.svelte';
	import IdentityPills from './identity-pills.svelte';

	let {
		id,
		label,
		onselect,
		onpill,
		selected
	}: {
		id: string;
		label: string;
		/** Makes the individuals buttons, for naming who they are. */
		onselect?: (box: LiveBox) => void;
		/** Makes only the names buttons, where a tap on the picture itself does something else. */
		onpill?: (box: LiveBox) => void;
		/** The sighting being named; its outline stands out. */
		selected?: string;
	} = $props();
	let frames = $state.raw<LiveFrame[]>([]);
	let width = $state(0);
	let height = $state(0);
	$effect(() =>
		live.onFrames(id, (value) => {
			frames = value;
		})
	);
</script>

<div
	class="pointer-events-none absolute inset-0"
	bind:clientWidth={width}
	bind:clientHeight={height}
>
	{#each frames as frame (frame.detector)}
		{#if frame.boxes.length}
			<div
				class="absolute inset-0"
				role={onselect || onpill ? 'group' : 'img'}
				aria-label={`${label}: ${frame.boxes.map(detectionBoxLabel).join('; ')}`}
			>
				<DetectionBoxes {frame} {width} {height} />
				<IdentityPills
					{frame}
					{width}
					{height}
					onselect={onselect ?? onpill}
					naming={onselect !== undefined}
					{selected}
				/>
			</div>
		{/if}
	{/each}
</div>
