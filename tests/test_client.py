"""Tests for the local file cache of the LDTk client.

The tests use synthetic FITS files and a stand-in for the FTP server, so they need no network
access.
"""
import os
from os.path import exists, join, realpath

import numpy as np
import pytest
from astropy.io import fits as pf

import ldtk.client as client_module
from ldtk.client import Client, FN_TEMPLATE_VISIR
from ldtk.core import SpecIntFile


@pytest.fixture
def good(tmp_path):
    path = str(tmp_path / 'good.fits')
    hdul = pf.HDUList([pf.PrimaryHDU(np.random.default_rng(0).random((20, 500))),
                       pf.ImageHDU(np.linspace(0.0, 1.0, 20))])
    hdul.writeto(path, checksum=True)
    return path


def damaged(good, kind):
    path = good.replace('good', kind)
    data = bytearray(open(good, 'rb').read())
    if kind == 'bad_checksum':
        data[len(data) // 4] ^= 0xff
    elif kind == 'bad_extension_checksum':
        data[-2880 + 16] ^= 0xff
    elif kind == 'truncated':
        data = data[:len(data) // 2]
    elif kind == 'empty':
        data = b''
    elif kind == 'not_fits':
        data = b'550 Failed to open file.\n' * 200
    with open(path, 'wb') as f:
        f.write(data)
    return path


KINDS = 'bad_checksum', 'bad_extension_checksum', 'truncated', 'empty', 'not_fits'


def test_good_files_are_kept(good):
    assert Client.__new__(Client).check_file_corruption([good, good]) is False
    assert exists(good)


def test_missing_and_other_files_are_ignored(good, tmp_path):
    other = tmp_path / 'notes.txt'
    other.write_text('not a spectrum')
    assert Client.__new__(Client).check_file_corruption([str(tmp_path / 'missing.fits'), str(other), good]) is False
    assert other.exists()


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('first', [True, False], ids=['first', 'after_good'])
def test_corrupt_files_are_removed(good, kind, first):
    bad = damaged(good, kind)
    files = [bad, good] if first else [good, bad]
    assert Client.__new__(Client).check_file_corruption(files) is True
    assert not exists(bad)
    assert exists(good)


@pytest.mark.skipif(not exists('/proc/self/fd'), reason='needs /proc')
@pytest.mark.parametrize('kind', KINDS)
def test_corrupt_file_is_closed_before_it_is_removed(good, kind, monkeypatch):
    """Windows refuses to remove an open or a memory-mapped file."""
    bad = damaged(good, kind)
    still_open = []

    def remove(path):
        fds = [fd for fd in os.listdir('/proc/self/fd')
               if exists(f'/proc/self/fd/{fd}') and realpath(f'/proc/self/fd/{fd}') == realpath(path)]
        with open('/proc/self/maps') as f:
            still_open.append(bool(fds) or path in f.read())

    monkeypatch.setattr(client_module.os, 'remove', remove)
    assert Client.__new__(Client).check_file_corruption([good, bad]) is True
    assert still_open == [False]


class FakeFTP:
    """Serves `content` for every file, raising `fail_after` bytes into a transfer if set."""
    content = b''
    fail_after = None

    def __init__(self, *args): pass
    def login(self): pass
    def cwd(self, path): pass
    def close(self): pass

    def retrbinary(self, cmd, callback):
        if self.fail_after is None:
            callback(self.content)
        else:
            callback(self.content[:self.fail_after])
            raise ConnectionError('connection lost')


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(client_module, 'FTP', FakeFTP)
    monkeypatch.setattr(FakeFTP, 'fail_after', None)
    c = Client.__new__(Client)
    c.eftp, c.edir, c.verbosity, c._cache = 'server', 'dir', 0, str(tmp_path)
    c.files = [SpecIntFile(5500, 4.5, 0.0, str(tmp_path), FN_TEMPLATE_VISIR)]
    c.not_cached = 1
    return c


def test_download(client, good, monkeypatch):
    monkeypatch.setattr(FakeFTP, 'content', open(good, 'rb').read())
    assert client.download_uncached_files() is False
    assert client.files[0].local_exists
    assert client.not_cached == 0
    assert os.listdir(join(client._cache, client.files[0]._zstr)) == [client.files[0].name]


def test_interrupted_download_leaves_no_file(client, good, monkeypatch):
    monkeypatch.setattr(FakeFTP, 'content', open(good, 'rb').read())
    monkeypatch.setattr(FakeFTP, 'fail_after', 5000)
    with pytest.raises(ConnectionError):
        client.download_uncached_files()
    assert os.listdir(join(client._cache, client.files[0]._zstr)) == []
    assert client.not_cached == 1


def test_corrupt_download_is_removed(client, good, monkeypatch):
    monkeypatch.setattr(FakeFTP, 'content', open(damaged(good, 'bad_checksum'), 'rb').read())
    assert client.download_uncached_files() is True
    assert not client.files[0].local_exists
