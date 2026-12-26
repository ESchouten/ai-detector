<script lang="ts">
	import { untrack } from 'svelte';
	import { ArrowRight, Plus } from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import { Checkbox } from '#lib/components/ui/checkbox/index.ts';
	import * as Alert from '#lib/components/ui/alert/index.ts';
	import CameraPicture from '#lib/components/camera-picture.svelte';
	import CategoryDot from '#lib/components/category-dot.svelte';
	import DetectorEditor from '#lib/components/detector-editor.svelte';
	import { cameraSummary } from '#lib/cameras.ts';
	import type { Attempt } from '#lib/hooks/attempt.svelte.ts';
	import { refresh } from '#lib/remote-calls.ts';
	import { getCameras } from '#lib/remote/camera.remote.ts';
	import { getDetectors } from '#lib/remote/detector.remote.ts';
	import { getTasks, saveTasks } from '#lib/remote/setup.remote.ts';
	import { tickSaved } from '#lib/setup.ts';

	// The second step: a person ticks per camera what to do there, and presets fill in the rest.
	let {
		saving,
		onDone
	}: {
		saving: Attempt;
		onDone: () => Promise<void>;
	} = $props();
	const [cameras, detectors, tasks] = $derived(
		await Promise.all([getCameras(), getDetectors(), getTasks()])
	);
	const watched = (saved: typeof tasks) => saved.map(({ cameras }) => cameras);
	/** Per task the cameras that are ticked for it. */
	let ticked = $state.raw(untrack(() => watched(tasks)));
	const others = $derived(
		detectors.filter(
			({ identity, preset }) => !identity && !tasks.some((task) => task.preset === preset?.id)
		)
	);
	/** The other detector that is edited, or a new one. */
	let editing = $state<string | true>();

	function tick(task: number, chosen: string[]) {
		ticked = ticked.with(task, chosen);
	}
	function edit(detector?: string | true) {
		saving.error = '';
		editing = detector;
	}
	async function edited() {
		const before = watched(tasks);
		await refresh(getTasks());
		ticked = tickSaved(ticked, before, watched(await getTasks()));
		edit();
	}
	const save = () =>
		saving.run(async () => {
			await saveTasks(
				tasks.map(({ preset, identity }, task) => ({ preset, identity, cameras: ticked[task] }))
			);
			await refresh(getCameras(), getDetectors(), getTasks());
			await onDone();
		}, 'Could not save settings.');
</script>

{#if editing}
	<DetectorEditor
		{saving}
		initial={detectors.find(({ id }) => id === editing)}
		onDone={edited}
		onCancel={async () => edit()}
	/>
{:else}
	<div class="flex flex-col gap-8">
		{#if tasks.length}
			<ul class="panel divide-y">
				{#each tasks as { name, about }, task (task)}
					{const all = $derived(ticked[task].length === cameras.length)}
					<li class="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 px-4 py-3.5">
						<div class="flex min-w-0 flex-1 basis-64 flex-col">
							<p class="text-sm font-medium">{name}</p>
							<p class="text-sm text-muted-foreground">{about}</p>
						</div>
						{#if cameras.length > 1}
							<Button
								variant="outline"
								size="sm"
								disabled={saving.pending}
								onclick={() => tick(task, all ? [] : cameras.map(({ id }) => id))}
							>
								{all ? 'No camera' : 'All cameras'}
								<span class="sr-only">· {name}</span>
							</Button>
						{/if}
					</li>
				{/each}
			</ul>
			<ul class="grid gap-4 sm:grid-cols-2">
				{#each cameras as camera (camera.id)}
					<li class="panel overflow-hidden">
						<CameraPicture id={camera.id} label={camera.name} />
						<fieldset class="flex flex-col py-1.5" disabled={saving.pending}>
							<legend class="sr-only">{camera.name}</legend>
							{#each tasks as { name }, task (task)}
								{const id = $derived(`task-${task}-${camera.id}`)}
								<label
									for={id}
									class="flex cursor-pointer items-center gap-3 px-4 py-2.5 text-sm font-medium transition-colors hover:bg-accent/60"
								>
									<Checkbox
										{id}
										disabled={saving.pending}
										checked={ticked[task].includes(camera.id)}
										onCheckedChange={(checked) =>
											tick(
												task,
												checked
													? [...ticked[task], camera.id]
													: ticked[task].filter((other) => other !== camera.id)
											)}
									/>
									{name}
								</label>
							{/each}
						</fieldset>
					</li>
				{/each}
			</ul>
		{/if}
		{#if others.length}
			<ul class="panel divide-y">
				{#each others as { id, name, preset, cameras: watched } (id)}
					<li class="flex items-center gap-3 px-4 py-3.5">
						<CategoryDot seed={preset?.id ?? name} />
						<div class="flex min-w-0 flex-1 flex-col">
							<p class="text-sm font-medium">{name}</p>
							<p class="text-sm text-muted-foreground">{cameraSummary(watched, cameras)}</p>
						</div>
						<Button
							variant="outline"
							size="sm"
							disabled={saving.pending}
							aria-label={`Edit ${name}`}
							onclick={() => edit(id)}
						>
							Edit
						</Button>
					</li>
				{/each}
			</ul>
		{/if}
		{#if saving.error}
			<Alert.Root variant="destructive">
				<Alert.Title>Setup needs attention</Alert.Title>
				<Alert.Description>{saving.error}</Alert.Description>
			</Alert.Root>
		{/if}
		<div class="flex flex-wrap gap-3">
			<Button size="lg" disabled={saving.pending} onclick={save}>
				{saving.pending ? 'Saving…' : 'Continue'}
				{#if !saving.pending}<ArrowRight data-icon="inline-end" aria-hidden="true" />{/if}
			</Button>
			<Button size="lg" variant="outline" disabled={saving.pending} onclick={() => edit(true)}>
				<Plus data-icon="inline-start" aria-hidden="true" />
				{tasks.length ? 'Detect something else' : 'Add a detector'}
			</Button>
		</div>
	</div>
{/if}
