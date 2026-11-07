import copy
import json
import unittest
from datetime import timedelta
from unittest.mock import patch

from src.archive_history import validate_archive_history
from src.fetcher import DrawRecord, save_to_csv
from src.recommendations import archive_interactive, issue_detail, recommendation_tick, settle_archives
from src.research.audit import digest, history_digest, read_checked
import test_recommendations as fixture


class ArchiveHistoryTests(unittest.TestCase):
    setUp = fixture.ArchiveTests.setUp
    freeze = fixture.ArchiveTests.freeze

    def historical(self):
        self.freeze()
        self.records.append(DrawRecord('2020041',self.now.date(),frozenset(range(1,21))))
        save_to_csv(self.records,self.data/'kl8_history.csv')
        self.now+=timedelta(hours=12)
        meta={'data_cutoff':'2020040','history_sha256':history_digest(self.records[:-1]),
              'history_count':40,'basis':'model','objective':'compact_pool_draw_recall',
              'ranking':list(range(1,81))}
        plan={'issue':'2020041','mode':'single_multi','pick_n':10,'number_mode':'per_issue',
              'tickets':[list(range(1,11))],'strategy_name':'pool:model:10','pool_metadata':meta}
        result=archive_interactive(self.data,plan,self.records,clock=self.clock)
        return self.data/f'recommendations/interactive/2020041/{result["archive_id"]}.json'

    def legacy(self):
        path=self.historical();e=read_checked(path)
        for key in ('cache_data_cutoff','cache_history_count','cache_history_sha256','history_count'):
            e['payload'].pop(key)
        e['payload']['input_history_sha256']=history_digest(self.records)
        e['sha256']=digest(e['payload']);path.write_text(json.dumps(e))
        return path

    def test_new_historical_archive_separates_model_input_from_available_cache(self):
        path=self.historical();p=read_checked(path)['payload'];original=path.read_bytes()
        self.assertEqual((p['history_count'],p['cache_history_count']),(40,41))
        self.assertEqual(p['input_history_sha256'],p['plan']['pool_metadata']['history_sha256'])
        self.assertNotEqual(p['input_history_sha256'],p['cache_history_sha256'])
        self.assertIsNone(validate_archive_history(p,self.records))
        self.assertTrue(issue_detail(self.data,'2020041','interactive:'+path.stem)['provenance']['known_outcome_at_generation'])
        self.assertEqual(settle_archives(self.data,self.records),2)
        self.assertEqual(path.read_bytes(),original)

    def test_legacy_historical_bug_is_verified_without_rewriting_or_reforecasting(self):
        path=self.legacy();original=path.read_bytes()
        with patch('src.recommendations.forecast_next',side_effect=AssertionError('no reforecast')):
            daily=issue_detail(self.data,'2020041')
            historical=issue_detail(self.data,'2020041','interactive:'+path.stem)
            self.assertEqual(settle_archives(self.data,self.records),2)
            self.assertEqual(settle_archives(self.data,self.records),0)
        self.assertEqual(daily['archive_id'],'daily')
        proof=historical['provenance']['history_validation']
        self.assertEqual(proof['status'],'legacy_historical_cache_digest_verified')
        self.assertEqual((proof['input_data_cutoff'],proof['cache_data_cutoff']),('2020040','2020041'))
        self.assertFalse(proof['pre_draw_evidence'])
        self.assertTrue(historical['provenance']['known_outcome_at_generation'])
        reviewed=read_checked(self.data/f'recommendations/reviews/2020041/{path.stem}.json')['payload']
        self.assertEqual(reviewed['history_validation'],proof)
        self.assertEqual(path.read_bytes(),original)

    def test_legacy_match_remains_verifiable_after_cache_grows(self):
        p=read_checked(self.legacy())['payload']
        later=self.records+[DrawRecord('2020042',self.records[-1].draw_date+timedelta(days=1),frozenset(range(21,41)))]
        self.assertEqual(validate_archive_history(p,later)['cache_data_cutoff'],'2020041')

    def test_legacy_exception_rejects_daily_predraw_wrong_history_and_wrong_metadata(self):
        original=read_checked(self.legacy())['payload']
        changes=[{'kind':'daily'},{'known_outcome_at_generation':False},
                 {'cache_data_cutoff':'2020041'},{'input_history_sha256':'0'*64},
                 {'published_at':'2020-02-09T23:59:59+08:00'}]
        for change in changes:
            with self.subTest(change=change),self.assertRaises(ValueError):
                validate_archive_history({**original,**change},self.records)
        for key,value in (('history_count',39),('history_sha256','f'*64),('data_cutoff','2020039'),('objective','other')):
            p=copy.deepcopy(original);p['plan']['pool_metadata'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_archive_history(p,self.records)
        changed=self.records[:-1]+[DrawRecord('2020041',self.records[-1].draw_date,frozenset(range(21,41)))]
        with self.assertRaises(ValueError):validate_archive_history(original,changed)

    def test_unrelated_invalid_history_cannot_hide_valid_daily_pools(self):
        path=self.legacy();e=read_checked(path);e['payload']['input_history_sha256']='0'*64
        e['sha256']=digest(e['payload']);path.write_text(json.dumps(e));original=path.read_bytes()
        detail=issue_detail(self.data,'2020041')
        self.assertEqual(detail['archive_id'],'daily');self.assertEqual(len(detail['strategies']),39)
        with self.assertRaises(ValueError):issue_detail(self.data,'2020041','interactive:'+path.stem)
        self.assertEqual(path.read_bytes(),original)

    def test_failed_old_review_is_reported_without_blocking_new_daily_publication(self):
        path=self.legacy();e=read_checked(path);e['payload']['input_history_sha256']='0'*64
        e['sha256']=digest(e['payload']);path.write_text(json.dumps(e));original=path.read_bytes()
        self.now+=timedelta(hours=12)
        (self.data/'recommendations.json').write_text(json.dumps({**self.settings,'enabled':True}))
        result=recommendation_tick(self.data,clock=self.clock)
        self.assertEqual((result['status'],result['issue']),('frozen','2020042'))
        self.assertIn('历史前缀',result['review_error']);self.assertIsNone(result['settled_archives'])
        future=self.data/'recommendations/daily/2020042.json';before=future.read_bytes()
        self.assertEqual(read_checked(future)['payload']['input_history_sha256'],history_digest(self.records))
        retry=recommendation_tick(self.data,clock=self.clock)
        self.assertEqual(retry['status'],'already_frozen');self.assertIn('review_error',retry)
        self.assertEqual(path.read_bytes(),original);self.assertEqual(future.read_bytes(),before)

    def test_new_archive_rejects_inconsistent_explicit_model_history(self):
        path=self.historical();plan=read_checked(path)['payload']['plan']
        plan['pool_metadata']['history_count']=39
        with self.assertRaises(ValueError):archive_interactive(self.data,plan,self.records,clock=self.clock)

    def test_review_failure_cannot_extend_publication_deadline(self):
        path=self.legacy();e=read_checked(path);e['payload']['input_history_sha256']='0'*64
        e['sha256']=digest(e['payload']);path.write_text(json.dumps(e));original=path.read_bytes()
        self.now+=timedelta(hours=22)
        (self.data/'recommendations.json').write_text(json.dumps({**self.settings,'enabled':True}))
        result=recommendation_tick(self.data,clock=self.clock)
        self.assertEqual(result['status'],'missed_cutoff');self.assertIn('review_error',result)
        self.assertFalse((self.data/'recommendations/daily/2020042.json').exists())
        self.assertEqual(path.read_bytes(),original)


if __name__=='__main__':unittest.main()
