<script lang="ts">
	import { untrack } from 'svelte';
	import { Button } from '$lib/components/ui/button';
	import * as Dialog from '$lib/components/ui/dialog';
	import AreaOutline, { tappedPoint } from '$lib/components/area-outline.svelte';
	import CameraPicture from '$lib/components/camera-picture.svelte';
	import { plural } from '$lib/format';
	import { placeCameraMode, type PicturePoint, type ProviderPlace } from '$lib/individuals';

	// Where an individual comes out of a place is one point: found on this camera, or set by a tap.
	let {
		camera,
		place,
		saving = false,
		onDone
	}: {
		camera: { id: string; label: string };
		place: ProviderPlace;
		/** While the change is saved, which takes as long as the detector needs to start again. */
		saving?: boolean;
		/** Called with the point, `'auto'` to find it on this camera, or `null` to turn it off. */
		onDone: (exit: PicturePoint | 'auto' | null) => void;
	} = $props();
	// Where the place stands, as an earlier version marked it as well. It decides together with the
	// point, so a tap replaces it.
	const before = untrack(() => place.areas[camera.id]);
	const mode = untrack(() => placeCameraMode(place, camera.id));
	const counted = untrack(() => place.finding[camera.id] ?? 0);
	let point = $state<PicturePoint | undefined>(
		untrack(() => place.exits[camera.id] ?? place.found[camera.id])
	);
	let tapped = $state(false);
</script>

<Dialog.Header>
	<Dialog.Title>{place.name} · {camera.label}</Dialog.Title>
	<Dialog.Description>
		{#if mode === 'off' && !tapped}
			{place.name} is not used on this camera yet. Tap where an individual comes out of it, just outside
			its gate, or let it be found by itself on this camera.
		{:else if mode === 'looking' && !tapped}
			Looking for where individuals come out of {place.name} on this camera:
			{plural(counted, ['# let-out', '# let-outs'])} so far. Tap where one comes out to mark it yourself.
			{#if before}
				The dashed lines show how it was marked before. Your tap replaces them.
			{/if}
		{:else}
			Tap where an individual comes out of {place.name}, just outside its gate. The one the camera
			first sees there gets the name {place.name} gave.
			{#if mode === 'found' && !tapped}
				This point was found by itself, from where the individuals {place.name} let out were first seen.
			{/if}
			{#if before && !tapped}
				The dashed lines show how it was marked before. Your tap replaces them.
			{/if}
		{/if}
	</Dialog.Description>
</Dialog.Header>
<CameraPicture id={camera.id} label={camera.label} monitored ownShape>
	{#snippet overlay(size)}
		{#if before && !tapped}<AreaOutline area={before} {size} dashed />{/if}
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
				tapped = true;
			}}
		></button>
	{/snippet}
</CameraPicture>
<Dialog.Footer class="gap-2 sm:justify-between">
	<div class="flex flex-wrap gap-2">
		{#if mode === 'off' && tapped}
			<Button variant="outline" disabled={saving} onclick={() => onDone('auto')}>
				Find it by itself
			</Button>
		{:else if mode === 'found'}
			<Button variant="outline" disabled={saving} onclick={() => onDone('auto')}>Find again</Button>
		{:else if mode === 'marked'}
			<Button variant="outline" disabled={saving} onclick={() => onDone('auto')}>
				Find it by itself
			</Button>
		{/if}
		{#if mode !== 'off'}
			<Button variant="outline" disabled={saving} onclick={() => onDone(null)}>
				Not on this camera
			</Button>
		{/if}
	</div>
	{#if mode === 'off' && !tapped}
		<Button disabled={saving} onclick={() => onDone('auto')}>
			{saving ? 'Saving…' : 'Find it by itself'}
		</Button>
	{:else}
		<Button disabled={saving || !tapped || !point} onclick={() => onDone(point ?? null)}>
			{saving ? 'Saving…' : 'Save'}
		</Button>
	{/if}
</Dialog.Footer>
