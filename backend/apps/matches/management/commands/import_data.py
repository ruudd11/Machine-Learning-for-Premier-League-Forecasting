"""
Management command to import CSV data into the database.

Imports:
  - epl_all_schedule.csv -> Match, MatchStats, MatchOdds
  - epl_*_schedule_with_formations.csv -> formations onto existing matches
  - Team and Season records are created automatically.
"""

import pandas as pd
from django.core.management.base import BaseCommand
from django.conf import settings
from django.utils.dateparse import parse_datetime
from apps.core.models import Team, Season
from apps.matches.models import Match, MatchStats, MatchOdds


SEASON_MAP = {
    '2223': (2022, 2023),
    '2324': (2023, 2024),
    '2425': (2024, 2025),
    '2526': (2025, 2026),
}


class Command(BaseCommand):
    help = 'Import match data from CSV files into the database'

    def add_arguments(self, parser):
        parser.add_argument(
            '--data-dir',
            default=settings.DATA_DIR,
            help='Path to the data directory containing CSVs',
        )
        parser.add_argument(
            '--clear',
            action='store_true',
            help='Clear existing data before importing',
        )

    def handle(self, *args, **options):
        data_dir = options['data_dir']

        if options['clear']:
            self.stdout.write('Clearing existing data...')
            MatchOdds.objects.all().delete()
            MatchStats.objects.all().delete()
            Match.objects.all().delete()
            Season.objects.all().delete()
            Team.objects.all().delete()

        self._import_all_schedule(data_dir)
        self._import_formations(data_dir)
        self.stdout.write(self.style.SUCCESS('Import complete.'))

    def _ensure_season(self, code):
        code = str(code)
        start, end = SEASON_MAP.get(code, (int(code[:2]) + 2000, int(code[2:]) + 2000))
        season, _ = Season.objects.get_or_create(
            code=code, defaults={'start_year': start, 'end_year': end}
        )
        return season

    def _ensure_team(self, name):
        name = str(name).strip()
        team, _ = Team.objects.get_or_create(name=name)
        return team

    def _import_all_schedule(self, data_dir):
        filepath = f'{data_dir}/epl_all_schedule.csv'
        self.stdout.write(f'Loading {filepath}...')
        try:
            df = pd.read_csv(filepath)
        except FileNotFoundError:
            self.stdout.write(self.style.WARNING(f'{filepath} not found, skipping.'))
            return

        created_count = 0
        skipped_count = 0

        for _, row in df.iterrows():
            season_code = str(row.get('season', ''))
            if not season_code:
                skipped_count += 1
                continue

            season = self._ensure_season(season_code)
            home_team = self._ensure_team(row['home_team'])
            away_team = self._ensure_team(row['away_team'])

            # Parse date
            date_str = str(row.get('date', ''))
            date = parse_datetime(date_str) or pd.to_datetime(date_str, errors='coerce')
            if pd.isna(date):
                skipped_count += 1
                continue

            # Determine result
            ftr = str(row.get('FTR', ''))
            fthg = row.get('FTHG')
            ftag = row.get('FTAG')

            home_goals = int(fthg) if pd.notna(fthg) else None
            away_goals = int(ftag) if pd.notna(ftag) else None
            result = ftr if ftr in ('H', 'D', 'A') else ''

            game_str = str(row.get('game', ''))

            match, created = Match.objects.update_or_create(
                season=season,
                home_team=home_team,
                away_team=away_team,
                date=date,
                defaults={
                    'home_goals': home_goals,
                    'away_goals': away_goals,
                    'result': result,
                    'referee': str(row.get('referee', '')) if pd.notna(row.get('referee')) else '',
                    'game_id': game_str[:50] if game_str else None,
                },
            )

            if created:
                created_count += 1

            # Match Stats
            MatchStats.objects.update_or_create(
                match=match,
                defaults={
                    'ht_home_goals': int(row['HTHG']) if pd.notna(row.get('HTHG')) else None,
                    'ht_away_goals': int(row['HTAG']) if pd.notna(row.get('HTAG')) else None,
                    'ht_result': str(row.get('HTR', '')) if pd.notna(row.get('HTR')) else '',
                    'home_shots': int(row['HS']) if pd.notna(row.get('HS')) else None,
                    'away_shots': int(row['AS']) if pd.notna(row.get('AS')) else None,
                    'home_shots_on_target': int(row['HST']) if pd.notna(row.get('HST')) else None,
                    'away_shots_on_target': int(row['AST']) if pd.notna(row.get('AST')) else None,
                    'home_fouls': int(row['HF']) if pd.notna(row.get('HF')) else None,
                    'away_fouls': int(row['AF']) if pd.notna(row.get('AF')) else None,
                    'home_corners': int(row['HC']) if pd.notna(row.get('HC')) else None,
                    'away_corners': int(row['AC']) if pd.notna(row.get('AC')) else None,
                    'home_yellows': int(row['HY']) if pd.notna(row.get('HY')) else None,
                    'away_yellows': int(row['AY']) if pd.notna(row.get('AY')) else None,
                    'home_reds': int(row['HR']) if pd.notna(row.get('HR')) else None,
                    'away_reds': int(row['AR']) if pd.notna(row.get('AR')) else None,
                },
            )

            # Match Odds
            MatchOdds.objects.update_or_create(
                match=match,
                defaults={
                    'b365_home': float(row['B365H']) if pd.notna(row.get('B365H')) else None,
                    'b365_draw': float(row['B365D']) if pd.notna(row.get('B365D')) else None,
                    'b365_away': float(row['B365A']) if pd.notna(row.get('B365A')) else None,
                    'avg_home': float(row['AvgH']) if pd.notna(row.get('AvgH')) else None,
                    'avg_draw': float(row['AvgD']) if pd.notna(row.get('AvgD')) else None,
                    'avg_away': float(row['AvgA']) if pd.notna(row.get('AvgA')) else None,
                    'max_home': float(row['MaxH']) if pd.notna(row.get('MaxH')) else None,
                    'max_draw': float(row['MaxD']) if pd.notna(row.get('MaxD')) else None,
                    'max_away': float(row['MaxA']) if pd.notna(row.get('MaxA')) else None,
                    'b365_over_25': float(row['B365>2.5']) if pd.notna(row.get('B365>2.5')) else None,
                    'b365_under_25': float(row['B365<2.5']) if pd.notna(row.get('B365<2.5')) else None,
                },
            )

        self.stdout.write(f'  Created {created_count} matches, skipped {skipped_count}')

    def _import_formations(self, data_dir):
        filepath = f'{data_dir}/epl_2024_schedule_with_formations.csv'
        self.stdout.write(f'Loading formations from {filepath}...')
        try:
            df = pd.read_csv(filepath)
        except FileNotFoundError:
            self.stdout.write(self.style.WARNING(f'{filepath} not found, skipping formations.'))
            return

        updated = 0
        for _, row in df.iterrows():
            game_id = str(row.get('game_id', ''))
            home_formation = str(row.get('home_formation', '')) if pd.notna(row.get('home_formation')) else ''
            away_formation = str(row.get('away_formation', '')) if pd.notna(row.get('away_formation')) else ''

            if not game_id or (not home_formation and not away_formation):
                continue

            # Try to match by home/away team and date
            home_name = str(row.get('home_team', '')).strip()
            date_str = str(row.get('date', ''))

            matches = Match.objects.filter(
                home_team__name=home_name,
                date__date=pd.to_datetime(date_str).date() if date_str else None,
            )
            count = matches.update(home_formation=home_formation, away_formation=away_formation)
            updated += count

        self.stdout.write(f'  Updated formations on {updated} matches')
