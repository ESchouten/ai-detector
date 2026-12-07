<script lang="ts">
	import { untrack } from 'svelte';
	import { Button } from '$lib/components/ui/button';
	import * as Dialog from '$lib/components/ui/dialog';
	import AreaOutline, { tappedPoint } from '$lib/components/area-outline.svelte';
	import CameraPicture from '$lib/components/camera-picture.svelte';
	import type { PicturePoint, ProviderPlace } from '$lib/individuals';

	// Where an individual comes out of a place is one point: found by the detector, or set by a tap.
	let {
		camera,
		place,
		saving = false,
		onDone
	}: {
		camera: { id: string; label: string };
		place: ProviderPlace;
		/** While the point is saved, which takes as long as the detector needs to start again. */
		saving?: boolean;
		/** Called with the point, `null` to have it found by itself again. */
		onDone: (exit: PicturePoint | null) => void;
	} = $props();
	// Where the place stands, as an earlier version marked it as well. It decides together with the
	// point, so a tap replaces it.
	const before = untrack(() => place.areas[camera.id]);
	const found = untrack(() => place.found[camera.id]);
	let point = $state<PicturePoint | undefined>(untrack(() => place.exits[camera.id] ?? found));
	let changed = $state(false);
</script>

<Dialog.Header>
	<Dialog.Title>{place.name} · {camera.label}</Dialog.Title>
	<Dialog.Description>
		Tap where an individual comes out of {place.name}, just outside its gate. The one the camera
		first sees there gets the name {place.name} gave.
		{#if found && !changed}
			This point was found by itself, from where the individuals {place.name} let out were first seen.
		{/if}
		{#if before && !changed}
			The dashed lines show how it was marked before. Your tap replaces them.
		{/if}
		{#if !point}
			Without a point it is found by itself, once {place.name} has let out enough individuals.
		{/if}
	</Dialog.Description>
</Dialog.Header>
<CameraPicture id={camera.id} label={camera.label} monitored ownShape>
	{#snippet overlay(size)}
		{#if before && !changed}<AreaOutline area={before} {size} dashed />{/if}
		{#if point}
			{@const radius = Math.max(size.width, size.height) / 40}
			<svg
				viewBox={`0 0 ${size.width} ${size.height}`}
				preserveAspectRatio="xMidYMid meet"
				class="pointer-events-none absolute inset-0 size-full"
				aria-hidden="true"
			>
				<circle
					cx={point[0] * size.width}
					cy={point[1] * size.height}
					r={radius}
					fill="white"
					fill-opacity="0.35"
					stroke="white"
					stroke-width="2"
					vector-effect="non-scaling-stroke"
				/>
				<circle
					cx={point[0] * size.width}
					cy={point[1] * size.height}
					r={radius / 4}
					fill="white"
				/>
			</svg>
		{/if}
		<button
			type="button"
			class="absolute inset-0 z-10 cursor-crosshair"
			aria-label="Mark this point"
			disabled={saving}
			onclick={(event) => {
				point = tappedPoint(event, size);
				changed = true;
			}}
		></button>
	{/snippet}
</CameraPicture>
<Dialog.Footer class="gap-2 sm:justify-between">
	<Button
		variant="outline"
		disabled={saving || (!point && (changed || !before))}
		onclick={() => {
			point = undefined;
			changed = true;
		}}>Clear</Button
	>
	<Button disabled={!changed || saving} onclick={() => onDone(point ?? null)}
		>{saving ? 'Saving…' : point || !changed ? 'Save' : 'Find it by itself'}</Button
	>
</Dialog.Footer>
