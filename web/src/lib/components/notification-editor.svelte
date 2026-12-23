<script lang="ts">
	import { untrack } from 'svelte';
	import { toast } from 'svelte-sonner';
	import { Button } from '#lib/components/ui/button/index.ts';
	import { Input } from '#lib/components/ui/input/index.ts';
	import { Checkbox } from '#lib/components/ui/checkbox/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import * as Alert from '#lib/components/ui/alert/index.ts';
	import { Attempt } from '#lib/hooks/attempt.svelte.ts';
	import { deleteRecipient, getRecipients, saveRecipient } from '#lib/remote/alerts.remote.ts';
	import { getDetectors } from '#lib/remote/detector.remote.ts';
	import { alertsTo, type WithId } from '#lib/configuration.ts';
	import { refresh } from '#lib/remote-calls.ts';
	import type { Recipient } from '#lib/schema.ts';
	import ConfirmRemove from './confirm-remove.svelte';
	import TelegramConnection from './telegram-connection.svelte';

	let {
		initial,
		inline = false,
		onSaved,
		onCancel
	}: {
		initial?: WithId<Recipient>;
		/** Only connect a recipient, inside an editor that chooses its detectors itself. */
		inline?: boolean;
		/** Told the ID of the recipient. */
		onSaved: (id: string) => void | Promise<void>;
		onCancel: () => void;
	} = $props();
	// One that only follows individuals has nothing to alert about.
	const detectors = (await getDetectors()).filter(({ identity }) => !identity);
	const recipients = await getRecipients();
	// The first gets every alert at any hour; there is nothing to divide yet.
	const first = !untrack(() => initial) && !recipients.length;
	let name = $state(untrack(() => initial?.name ?? 'My phone'));
	let token = $state(untrack(() => initial?.token ?? ''));
	let chat = $state(untrack(() => initial?.chat ?? ''));
	let quietStart = $state(untrack(() => initial?.quiet?.start ?? ''));
	let quietEnd = $state(untrack(() => initial?.quiet?.end ?? ''));
	const alerting = (recipient?: { id: string }) =>
		detectors.filter((detector) => recipient && alertsTo(detector, recipient.id));
	let selected = $state(
		untrack(() => (initial ? alerting(initial) : detectors)).map(({ id }) => id)
	);
	const saving = new Attempt();
	let connecting = $state(false);
	let received = $state(false);
	const existing = $derived(
		!initial ? recipients.find((known) => known.token === token && known.chat === chat) : undefined
	);
	// Both times, or none: half a period says nothing.
	const quiet = $derived(
		quietStart && quietEnd ? { start: quietStart, end: quietEnd } : existing?.quiet
	);
	const connectionUnchanged = $derived(initial && token === initial.token && chat === initial.chat);
	const readyForDetectors = $derived(Boolean(connectionUnchanged || received));
	const canSave = $derived(name.trim() && token && chat && (connectionUnchanged || received));
	const save = () =>
		saving.run(async () => {
			if (inline && existing) {
				await onSaved(existing.id);
				return;
			}
			const id = await saveRecipient({
				id: (initial ?? existing)?.id,
				recipient: {
					name: (existing?.name ?? name).trim(),
					token: token.trim(),
					chat: chat.trim(),
					quiet
				},
				...(!inline && {
					detectors: [...new Set([...alerting(existing).map(({ id }) => id), ...selected])]
				}),
				received
			});
			await refresh(getDetectors(), getRecipients());
			if (!inline) toast.success('Alert settings saved.');
			await onSaved(id);
		}, 'Could not save alerts. Your choices are still here.');
	const remove = (id: string) =>
		saving.run(async () => {
			await deleteRecipient(id);
			await refresh(getDetectors(), getRecipients());
			onCancel();
		}, 'Could not remove this recipient.');
</script>

<form
	class="flex flex-col gap-6"
	onsubmit={(event) => {
		event.preventDefault();
		// Enter in the token field submits before there is anything to save.
		if (canSave) void save();
	}}
>
	<div class={inline ? 'flex flex-col gap-5' : 'panel flex flex-col gap-5 p-5'}>
		<TelegramConnection
			{initial}
			bind:token
			bind:chat
			bind:received
			onRecipient={(found) => {
				if (!initial) name = found;
			}}
			bind:busy={connecting}
			disabled={saving.pending}
		/>
	</div>
	{#if readyForDetectors}
		{#if existing}
			<p class="text-sm">
				Already connected as <strong>{existing.name}</strong>. We’ll reuse this recipient.
			</p>
		{:else}
			<Field.Field class="max-w-md">
				<Field.Label for="notification-name">Recipient name</Field.Label>
				<Input
					id="notification-name"
					bind:value={name}
					disabled={saving.pending}
					required
					placeholder="Example: My phone"
				/>
			</Field.Field>
		{/if}
		{#if !inline && !first}
			<Field.Set>
				<Field.Legend>Which detectors alert this recipient?</Field.Legend>
				<Field.Description>Each detector alerts for all of its cameras.</Field.Description>
				<Field.Group class="gap-1">
					{#each detectors as { id, name } (id)}
						<label
							for={`alerts-${id}`}
							class="-mx-2 flex cursor-pointer items-center gap-3 rounded-lg px-2 py-2 hover:bg-accent"
						>
							<Checkbox
								id={`alerts-${id}`}
								checked={selected.includes(id)}
								disabled={saving.pending}
								onCheckedChange={(enabled) =>
									(selected = enabled
										? [...selected, id]
										: selected.filter((other) => other !== id))}
							/>
							<span class="text-sm font-medium">{name}</span>
						</label>
					{:else}
						<Field.Description>
							You can connect now and choose this recipient when you add a detector.
						</Field.Description>
					{/each}
				</Field.Group>
			</Field.Set>
			<Field.Set>
				<Field.Legend>Quiet hours</Field.Legend>
				<Field.Description>
					Alerts between these times still arrive, but without sound. Leave both empty for sound at
					any hour.
				</Field.Description>
				<Field.Group class="max-w-md sm:flex-row">
					<Field.Field>
						<Field.Label for="quiet-start">Quiet from</Field.Label>
						<Input id="quiet-start" type="time" bind:value={quietStart} disabled={saving.pending} />
					</Field.Field>
					<Field.Field>
						<Field.Label for="quiet-end">Until</Field.Label>
						<Input id="quiet-end" type="time" bind:value={quietEnd} disabled={saving.pending} />
					</Field.Field>
				</Field.Group>
			</Field.Set>
		{/if}
	{/if}
	{#if saving.error}
		<Alert.Root variant="destructive">
			<Alert.Title>Alerts need attention</Alert.Title>
			<Alert.Description>{saving.error}</Alert.Description>
		</Alert.Root>
	{/if}
	<div class="flex flex-wrap gap-3">
		{#if readyForDetectors}
			<Button type="submit" disabled={saving.pending || connecting || !canSave}>
				{saving.pending
					? 'Saving…'
					: initial
						? 'Save changes'
						: inline
							? 'Use this recipient'
							: 'Save recipient'}
			</Button>
		{/if}
		<Button onclick={onCancel} disabled={saving.pending} variant="outline">Cancel</Button>
	</div>
	{#if initial}
		{const recipient = $derived(initial)}
		<ConfirmRemove
			trigger="Remove this recipient…"
			title={`Remove “${recipient.name}”?`}
			description="Every detector will stop sending alerts to this recipient. Monitoring and saved recordings are kept. You can reconnect the recipient later."
			keep="Keep recipient"
			confirm="Remove recipient"
			disabled={saving.pending || connecting}
			onConfirm={() => remove(recipient.id)}
		/>
	{/if}
</form>
