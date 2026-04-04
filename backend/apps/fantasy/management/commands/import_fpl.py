"""
Management command to import FPL player data from JSON file.
Run fetch_fpl_data.py first to generate the data file,
then use this command to load into the database.
"""
import json
from django.core.management.base import BaseCommand
from apps.fantasy.models import FPLPlayer


class Command(BaseCommand):
    help = 'Import FPL player data from a JSON file into the database'

    def add_arguments(self, parser):
        parser.add_argument(
            '--file',
            type=str,
            default='data/fpl_players.json',
            help='Path to fpl_players.json (default: data/fpl_players.json)',
        )

    def handle(self, *args, **options):
        filepath = options['file']
        self.stdout.write(f"Loading from {filepath}...")

        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        players = data['players']
        self.stdout.write(f"Found {len(players)} players in file")

        # Clear existing data
        deleted_count = FPLPlayer.objects.count()
        FPLPlayer.objects.all().delete()
        if deleted_count:
            self.stdout.write(f"Cleared {deleted_count} existing players")

        # Bulk create - only players with minutes > 0
        fpl_objects = []
        for p in players:
            if p.get('minutes', 0) == 0:
                continue

            fpl_objects.append(FPLPlayer(
                fpl_id=p['fpl_id'],
                web_name=p['web_name'],
                first_name=p.get('first_name', ''),
                second_name=p.get('second_name', ''),
                team_name=p['team_name'],
                team_short=p['team_short'],
                position=p['position'],
                price=p.get('price', 0),
                total_points=p.get('total_points', 0),
                calculated_points=p.get('calculated_points', 0),
                points_per_game=p.get('points_per_game', 0),
                form=p.get('form', 0),
                bonus=p.get('bonus', 0),
                value_season=p.get('value_season', 0),
                value_form=p.get('value_form', 0),
                minutes=p.get('minutes', 0),
                starts=p.get('starts', 0),
                goals_scored=p.get('goals_scored', 0),
                assists=p.get('assists', 0),
                clean_sheets=p.get('clean_sheets', 0),
                goals_conceded=p.get('goals_conceded', 0),
                own_goals=p.get('own_goals', 0),
                penalties_saved=p.get('penalties_saved', 0),
                penalties_missed=p.get('penalties_missed', 0),
                yellow_cards=p.get('yellow_cards', 0),
                red_cards=p.get('red_cards', 0),
                saves=p.get('saves', 0),
                defensive_contribution=p.get('defensive_contribution', 0),
                expected_goals=p.get('expected_goals', 0),
                expected_assists=p.get('expected_assists', 0),
                expected_goal_involvements=p.get('expected_goal_involvements', 0),
                expected_goals_conceded=p.get('expected_goals_conceded', 0),
                influence=p.get('influence', 0),
                creativity=p.get('creativity', 0),
                threat=p.get('threat', 0),
                ict_index=p.get('ict_index', 0),
                xg_per_90=p.get('xg_per_90', 0),
                xa_per_90=p.get('xa_per_90', 0),
                xgi_per_90=p.get('xgi_per_90', 0),
                goals_conceded_per_90=p.get('goals_conceded_per_90', 0),
                clean_sheets_per_90=p.get('clean_sheets_per_90', 0),
                saves_per_90=p.get('saves_per_90', 0),
                dc_per_90=p.get('dc_per_90', 0),
                fdr_avg=p.get('fdr_avg', 0),
                fdr_next5=p.get('fdr_next5', []),
                selected_by_percent=p.get('selected_by_percent', 0),
                transfers_in=p.get('transfers_in', 0),
                transfers_out=p.get('transfers_out', 0),
                chance_of_playing=p.get('chance_of_playing'),
                news=p.get('news', ''),
            ))

        FPLPlayer.objects.bulk_create(fpl_objects, batch_size=200)
        self.stdout.write(self.style.SUCCESS(
            f"Imported {len(fpl_objects)} active FPL players"
        ))

        for pos in ['GK', 'DEF', 'MID', 'FWD']:
            count = FPLPlayer.objects.filter(position=pos).count()
            self.stdout.write(f"  {pos}: {count} players")
