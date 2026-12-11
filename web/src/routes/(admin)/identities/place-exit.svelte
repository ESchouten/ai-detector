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
		ignored = false,
		markedElsewhere = [],
		saving = false,
		onDone
	}: {
		camera: { id: string; label: string };
		place: ProviderPlace;
		/** Whether this place is explicitly turned off on this camera. */
		ignored?: boolean;
		/** Labels of other cameras where this place is manually marked. */
		markedElsewhere?: string[];
		/** While the point is saved, which takes as long as the detector needs to start again. */
		saving?: boolean;
		/** Called with the point, `false` to leave this camera off, or `null` to clear the entry. */
		onDone: (exit: PicturePoint | false | null) => void;
	} = $props();
	// Where the place stands, as an earlier version marked it as well. It decides together with the
	// point, so a tap replaces it.
	const before = untrack(() => place.areas[camera.id]);
	const markedHere = untrack(() => Boolean(place.exits[camera.id] ?? place.areas[camera.id]));
	const found = untrack(() => place.found[camera.id]);
	let point = $state<PicturePoint | undefined>(untrack(() => place.exits[camera.id] ?? found));
	let changed = $state(false);
	const canConfirmFound = $derived(Boolean(found && !changed && point));
	const canClearSaved = $derived(Boolean(changed && !point && (markedHere || found)));
	const canSave = $derived(
		!saving && (canConfirmFound || Boolean(changed && point) || canClearSaved)
	);
</script>

<Dialog.Header>
	<Dialog.Title>{place.name} · {camera.label}</Dialog.Title>
	<Dialog.Description>
		{#if ignored && !changed}
			{place.name} is turned off on this camera. Tap where an individual comes out to use this camera
			again.
		{:else if !point && markedElsewhere.length}
			{place.name} is marked on {markedElsewhere.join(', ')}, so this camera is not used. Tap where
			an individual comes out to add this camera too.
		{:else}
			Tap where an individual comes out of {place.name}, just outside its gate. The one the camera
			first sees there gets the name {place.name} gave.
			{#if found && !changed}
				This point was found by itself, from where the individuals {place.name} let out were first seen.
				Save it to keep using only this camera.
			{/if}
			{#if before && !changed}
				The dashed lines show how it was marked before. Your tap replaces them.
			{/if}
			{#if !point}
				Without a point it is found by itself, once {place.name} has let out enough individuals.
			{/if}
		{/if}
	</Dialog.Description>
</Dialog.Header>
<CameraPicture id={camera.id} label={camera.label} monitored ownShape>
	{#snippet overlay(size)}
		{#if before && !changed}<AreaOutline area={before} {size} dashed />{/if}
		{#if point}
			{@const radius = Math.max(size.width, size.height) / 40}
			<!-- Dark halos behind the white marker keep it readable in direct sunlight and night frames. -->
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
					fill="rgb(0 0 0 / 0.25)"
					stroke="rgb(0 0 0 / 0.85)"
					stroke-width="6"
					vector-effect="non-scaling-stroke"
				/>
				<circle
					cx={point[0] * size.width}
					cy={point[1] * size.height}
					r={radius}
					fill="none"
					stroke="white"
					stroke-width="2.5"
					vector-effect="non-scaling-stroke"
				/>
				<circle
					cx={point[0] * size.width}
					cy={point[1] * size.height}
					r={radius / 3}
					fill="rgb(0 0 0 / 0.85)"
				/>
				<circle
					cx={point[0] * size.width}
					cy={point[1] * size.height}
					r={radius / 5}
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
	<div class="flex flex-wrap gap-2">
		{#if ignored && !changed}
			<Button variant="outline" disabled={saving} onclick={() => onDone(null)}>
				{markedElsewhere.length ? 'Clear' : 'Find it by itself'}
			</Button>
		{:else if !ignored && !markedElsewhere.length}
			<Button variant="outline" disabled={saving} onclick={() => onDone(false)}>
				Not on this camera
			</Button>
		{/if}
		{#if point || (!changed && before)}
			<Button
				variant="outline"
				disabled={saving}
				onclick={() => {
					point = undefined;
					changed = markedHere || Boolean(found);
				}}>Clear</Button
			>
		{/if}
	</div>
	<Button disabled={!canSave} onclick={() => onDone(point ?? null)}
		>{saving
			? 'Saving…'
			: point || !canClearSaved
				? 'Save'
				: markedElsewhere.length
					? 'Remove'
					: 'Find it by itself'}</Button
	>
</Dialog.Footer>
