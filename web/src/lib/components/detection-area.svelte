<script lang="ts">
	import { untrack } from 'svelte';
	import { Button } from '$lib/components/ui/button';
	import * as Dialog from '$lib/components/ui/dialog';
	import type { Area } from '$lib/detector-editor';
	import AreaOutline from './area-outline.svelte';
	import CameraPicture from './camera-picture.svelte';
	import SegmentedControl from './segmented-control.svelte';
	let {
		camera,
		area: saved,
		exit: savedExit = [],
		place,
		onDone
	}: {
		camera: { id: string; label: string };
		area: Area;
		/** Where an individual comes out of the place, when that is marked too. */
		exit?: Area;
		/** The place of an identity provider to mark in the picture, instead of the area to watch. */
		place?: string;
		/**
		 * Called with the chosen area, empty for the whole picture or for a place not in it, and
		 * with the place's exit, empty for none.
		 */
		onDone: (area: Area, exit: Area) => void;
	} = $props();
	// A place has two areas, of which one is drawn at a time.
	let areas = $state(untrack(() => $state.snapshot({ area: saved, exit: savedExit })));
	let drawing = $state<'area' | 'exit'>('area');
	const area = $derived(areas[drawing]);
	const other = $derived(areas[drawing === 'area' ? 'exit' : 'area']);
	const unfinished = (corners: Area) => corners.length > 0 && corners.length < 3;

	/** The tapped point as fractions of the picture, which `object-contain` centres in the box. */
	function addCorner(event: MouseEvent, size: { width: number; height: number }) {
		const box = (event.currentTarget as HTMLElement).getBoundingClientRect();
		const scale = Math.min(box.width / size.width, box.height / size.height);
		const fraction = (offset: number, length: number, shown: number) =>
			Math.min(1, Math.max(0, (offset - (length - shown) / 2) / shown));
		areas[drawing].push([
			fraction(event.clientX - box.left, box.width, size.width * scale),
			fraction(event.clientY - box.top, box.height, size.height * scale)
		]);
	}
</script>

<Dialog.Header>
	{#if place}
		<Dialog.Title>{place} · {camera.label}</Dialog.Title>
		<Dialog.Description>
			{#if drawing === 'area'}
				Tap the corners of the spot where an individual stands while {place} reads who it is. One that
				stood there and walks away gets that name.
			{:else}
				Does the camera hardly see who stands there, as in a dark milking box? Then also tap the
				corners of where an individual comes out of {place}. One that comes out there gets that name
				instead.
			{/if}
		</Dialog.Description>
	{:else}
		<Dialog.Title>Detection area · {camera.label}</Dialog.Title>
		<Dialog.Description>
			Tap the corners of the area to watch. A detection counts when the middle of its box is inside
			it.
		</Dialog.Description>
	{/if}
</Dialog.Header>
{#if place}
	<SegmentedControl
		label="What to mark"
		options={[
			{ value: 'area', label: 'Where it stands' },
			{ value: 'exit', label: 'Where it comes out' }
		]}
		value={drawing}
		onChange={(value) => (drawing = value)}
	/>
{/if}
<CameraPicture id={camera.id} label={camera.label} ownShape>
	{#snippet overlay(size)}
		{#if other.length}<AreaOutline area={other} {size} dashed />{/if}
		{#if area.length}<AreaOutline {area} {size} corners />{/if}
		<button
			type="button"
			class="absolute inset-0 z-10 cursor-crosshair"
			aria-label="Add a corner here"
			onclick={(event) => addCorner(event, size)}
		></button>
	{/snippet}
</CameraPicture>
<Dialog.Footer class="gap-2 sm:justify-between">
	<div class="flex gap-2">
		<Button variant="outline" disabled={!area.length} onclick={() => areas[drawing].pop()}
			>Undo corner</Button
		>
		<Button variant="outline" disabled={!area.length} onclick={() => (areas[drawing] = [])}
			>Clear</Button
		>
	</div>
	<Button
		disabled={unfinished(areas.area) || unfinished(areas.exit)}
		onclick={() => onDone($state.snapshot(areas.area), $state.snapshot(areas.exit))}
		>{areas.area.length
			? 'Save area'
			: place
				? 'Not in this picture'
				: 'Watch the whole picture'}</Button
	>
</Dialog.Footer>
