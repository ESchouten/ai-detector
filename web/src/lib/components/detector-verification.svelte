<script lang="ts">
	import { Sparkles } from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import * as NativeSelect from '#lib/components/ui/native-select/index.ts';
	import { askThrough, withoutCheck } from '#lib/ai-check.ts';
	import type { WithId } from '#lib/configuration.ts';
	import type { AiConnection, DetectorConfig } from '#lib/schema.ts';
	let {
		detector = $bindable(),
		connections,
		disabled = false,
		addConnection,
		onChoose
	}: {
		detector: DetectorConfig;
		connections: WithId<AiConnection>[];
		disabled?: boolean;
		addConnection: () => void;
		onChoose: () => void;
	} = $props();
	const used = $derived(detector.vlm.find(({ connection }) => connection)?.connection);
	function choose(connection: string) {
		onChoose();
		detector = connection ? askThrough(detector, connection) : withoutCheck(detector);
	}
</script>

{#if detector.vlm.length}
	<Field.Set>
		<Field.Legend>
			AI check <span class="font-normal text-muted-foreground">(optional)</span>
		</Field.Legend>
		<Field.Description>
			Let AI look at each clip before an alert is sent, to filter out false alarms. The preset
			supplies the question.
		</Field.Description>
		{#if connections.length}
			<Field.Field class="max-w-md">
				<Field.Label for="detector-ai-connection">Check detections with</Field.Label>
				<NativeSelect.Root
					id="detector-ai-connection"
					value={used ?? ''}
					onchange={(event) => choose(event.currentTarget.value)}
					{disabled}
				>
					<NativeSelect.Option value="">Off</NativeSelect.Option>
					{#each connections as { id, name } (id)}
						<NativeSelect.Option value={id}>{name}</NativeSelect.Option>
					{/each}
				</NativeSelect.Root>
			</Field.Field>
		{/if}
		<Button variant="outline" class="self-start" onclick={addConnection} {disabled}>
			<Sparkles data-icon="inline-start" aria-hidden="true" />{connections.length
				? 'Add another connection'
				: 'Connect AI check'}
		</Button>
	</Field.Set>
{/if}
